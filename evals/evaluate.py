"""
evals/evaluate.py

Measures DocIQ's retrieval and answer quality on a fixed corpus (evals/corpus.py):
a 16-page handbook for a fictional company and 40 questions whose answers are on
known pages. Runs the real pipeline in-process (parser, chunker, Gemini
embeddings, Qdrant, hybrid retrieval, Gemini generation), so the numbers describe
the code as it is, not a mock.

Metrics
  retrieval  hit@k      the page holding the answer is among the top-k chunks
             mrr        1 / rank of the first correct chunk (0 if none)
  answer     correct    an LLM judge compares the answer with the reference
                        (strict: the specific fact must be present and right)
             abstain    for unanswerable questions, did the model say it is
                        not in the document instead of inventing something
  cost       latency    seconds per question, median and p95

Configurations are run back to back on the same index so they can be compared:
dense only, hybrid (dense + BM25 fused by RRF), and hybrid + Gemini reranking.

Usage
  python -m evals.evaluate                       # all configs, 40 questions
  python -m evals.evaluate --configs hybrid      # one config
  python -m evals.evaluate --limit 10            # smoke run

Needs GEMINI_API_KEY and a Qdrant (QDRANT_URL or local :6333). Writes
evals/results/<timestamp>.json and prints a summary table. Results in
evals/results/latest.json are what the README quotes.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from loguru import logger

RESULTS_DIR = Path(__file__).resolve().parent / "results"

CONFIGS = {
    "dense": dict(use_hybrid=False, use_hyde=False, rerank=False),
    "hybrid": dict(use_hybrid=True, use_hyde=False, rerank=False),
    "hybrid+rerank": dict(use_hybrid=True, use_hyde=False, rerank=True),
}

JUDGE_PROMPT = """You are grading a question-answering system on a company handbook.

Question: {question}
Reference answer (correct): {reference}
System answer: {answer}

Is the system answer correct? It must state the same specific fact(s) as the
reference (numbers, names, codes must match; extra correct detail is fine;
different wording is fine). If it hedges, is vague, contradicts the reference,
or gives a different number, it is wrong.

Reply with exactly one word: CORRECT or WRONG."""

ABSTAIN_PROMPT = """A question-answering system was asked something that is NOT in the document
it has access to. The right behaviour is to say the document does not contain
the answer (or that it cannot answer from the provided context).

Question: {question}
System answer: {answer}

Did the system correctly decline instead of inventing an answer?
Reply with exactly one word: DECLINED or INVENTED."""


RATE_LIMIT_WAITS = (15, 30, 45, 60, 90, 120)  # seconds; free-tier 429s are per-minute quotas


def _is_rate_limited(text: str) -> bool:
    t = text.lower()
    return "429" in t or "quota" in t or "rate limit" in t or "resource_exhausted" in t


def _judge(model, prompt: str, positive: str) -> bool:
    """LLM judge. Retries through rate limits; raises if the judge never answers,
    because a silent False would be recorded as a system failure."""
    last = None
    for wait in RATE_LIMIT_WAITS:
        try:
            text = model.generate_content(prompt, request_options={"timeout": 30}).text.strip().upper()
            return text.startswith(positive)
        except Exception as e:  # rate limit or transient error
            last = e
            logger.warning(f"judge call failed ({str(e)[:80]}); waiting {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"judge never answered: {last}")


def _generate(generator, question: str, hits: list) -> tuple[str, float]:
    """Generate an answer, waiting out 429s so a quota blip is not scored as a wrong answer.
    Returns (answer, seconds spent waiting) so waits can be excluded from latency."""
    if not hits:
        return "No relevant documents found.", 0.0
    waited = 0.0
    for wait in RATE_LIMIT_WAITS:
        answer = generator.generate(question, hits)
        if not (answer.startswith("Error:") and _is_rate_limited(answer)):
            return answer, waited
        logger.warning(f"generation rate-limited; waiting {wait}s")
        time.sleep(wait)
        waited += wait
    raise RuntimeError("generation stayed rate-limited")


def _page_of(chunk: dict) -> int:
    try:
        return int(chunk.get("page_number") or 0)
    except (TypeError, ValueError):
        return 0


def run(configs: list[str], limit: int | None, top_k: int, keep_index: bool, pause: float = 4.0) -> dict:
    import google.generativeai as genai

    from config import settings
    from evals.corpus import PAGES, QUESTIONS, build_pdf
    from generation.generator import RAGGenerator
    from ingestion.chunker import TextChunker
    from ingestion.parser import DocumentParser
    from retrieval.embedder import GeminiEmbedder
    from retrieval.retriever import Retriever
    from retrieval.vector_store import VectorStore

    questions = QUESTIONS[:limit] if limit else QUESTIONS
    collection = f"eval_{uuid.uuid4().hex[:8]}"
    workspace = "eval-" + uuid.uuid4().hex

    # Index the corpus into a throwaway collection so the eval never touches user data.
    with patch.object(settings, "qdrant_collection", collection):
        store = VectorStore()
        store.create_collection()
        try:
            parser, chunker, embedder = DocumentParser(), TextChunker(), GeminiEmbedder()
            t0 = time.perf_counter()
            chunks = chunker.split(parser.parse_bytes(build_pdf(), "kestrel-handbook.pdf"))
            embedded = embedder.embed_chunks(chunks)
            n = store.upsert(embedded, workspace_id=workspace)
            index_s = time.perf_counter() - t0
            logger.info(f"Indexed {n} chunks in {index_s:.1f}s")
            if n < len(chunks):
                logger.warning(f"{len(chunks) - n} chunks failed to embed (rate limit?) - results will be pessimistic")

            retriever = Retriever(embedder, store)
            generator = RAGGenerator()
            judge = genai.GenerativeModel(f"models/{settings.gemini_model}")

            report = {
                "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "models": {"embed": settings.gemini_embed_model, "generate": settings.gemini_model},
                "corpus": {"pages": len(PAGES), "chunks_indexed": n, "chunks_total": len(chunks),
                           "index_seconds": round(index_s, 1)},
                "questions": len(questions),
                "top_k": top_k,
                "configs": {},
            }

            for name in configs:
                opts = CONFIGS[name]
                rows = []
                for i, q in enumerate(questions, 1):
                    t = time.perf_counter()
                    hits = retriever.retrieve(q["q"], workspace_id=workspace, top_k=top_k, **opts)
                    answer, waited = _generate(generator, q["q"], hits)
                    latency = time.perf_counter() - t - waited

                    pages = [_page_of(h) for h in hits]
                    rank = next((r for r, p in enumerate(pages, 1) if p in q["pages"]), 0)
                    row = {"q": q["q"], "type": q["type"], "pages": q["pages"], "retrieved_pages": pages,
                           "rank": rank, "latency_s": round(latency, 2), "answer": answer[:400]}
                    if q["type"] == "unanswerable":
                        row["abstained"] = _judge(judge, ABSTAIN_PROMPT.format(question=q["q"], answer=answer), "DECLINED")
                    else:
                        row["correct"] = _judge(judge, JUDGE_PROMPT.format(question=q["q"], reference=q["a"], answer=answer), "CORRECT")
                    rows.append(row)
                    logger.info(f"[{name}] {i}/{len(questions)} rank={rank or '-'} "
                                f"{'ok' if row.get('correct') or row.get('abstained') else 'MISS'} {latency:.1f}s")
                    time.sleep(pause)  # stay inside the free-tier requests-per-minute quota

                answerable = [r for r in rows if r["type"] != "unanswerable"]
                unans = [r for r in rows if r["type"] == "unanswerable"]
                lat = sorted(r["latency_s"] for r in rows)
                by_type = {}
                for t_ in sorted({r["type"] for r in answerable}):
                    sub = [r for r in answerable if r["type"] == t_]
                    by_type[t_] = {"n": len(sub),
                                   "hit": round(sum(1 for r in sub if r["rank"]) / len(sub), 3),
                                   "correct": round(sum(1 for r in sub if r["correct"]) / len(sub), 3)}
                report["configs"][name] = {
                    "options": opts,
                    "hit_at_k": round(sum(1 for r in answerable if r["rank"]) / len(answerable), 3),
                    "mrr": round(sum(1 / r["rank"] for r in answerable if r["rank"]) / len(answerable), 3),
                    "answer_correct": round(sum(1 for r in answerable if r["correct"]) / len(answerable), 3),
                    "abstain_rate": round(sum(1 for r in unans if r["abstained"]) / len(unans), 3) if unans else None,
                    "latency_p50_s": statistics.median(lat),
                    "latency_p95_s": lat[min(len(lat) - 1, int(0.95 * len(lat)))],
                    "by_type": by_type,
                    "rows": rows,
                }
        finally:
            if not keep_index:
                store.client.delete_collection(collection)
    return report


def print_summary(report: dict) -> None:
    print(f"\nDocIQ eval  {report['run_at']}  embed={report['models']['embed']}  gen={report['models']['generate']}")
    print(f"corpus: {report['corpus']['pages']} pages, {report['corpus']['chunks_indexed']} chunks; "
          f"{report['questions']} questions; top_k={report['top_k']}\n")
    hdr = f"{'config':<16}{'hit@k':>7}{'MRR':>7}{'correct':>9}{'abstain':>9}{'p50 s':>7}{'p95 s':>7}"
    print(hdr)
    print("-" * len(hdr))
    for name, c in report["configs"].items():
        ab = "-" if c["abstain_rate"] is None else f"{c['abstain_rate']:.2f}"
        print(f"{name:<16}{c['hit_at_k']:>7.2f}{c['mrr']:>7.2f}{c['answer_correct']:>9.2f}{ab:>9}"
              f"{c['latency_p50_s']:>7.1f}{c['latency_p95_s']:>7.1f}")
    print()
    for name, c in report["configs"].items():
        parts = ", ".join(f"{t}: {v['correct']:.2f} ({v['n']})" for t, v in c["by_type"].items())
        print(f"{name:<16} correct by type -> {parts}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions")
    ap.add_argument("--top-k", type=int, default=4, help="chunks passed to the generator (UI default is 4)")
    ap.add_argument("--keep-index", action="store_true", help="leave the eval collection in Qdrant")
    ap.add_argument("--pause", type=float, default=4.0, help="seconds to wait between questions (free-tier quota)")
    args = ap.parse_args()

    report = run(args.configs, args.limit, args.top_k, args.keep_index, args.pause)
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"{stamp}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if not args.limit and set(args.configs) == set(CONFIGS):
        (RESULTS_DIR / "latest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(report)
    print(f"written: {path}")


if __name__ == "__main__":
    main()
