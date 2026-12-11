"""
api/main.py  —  UPGRADED
New endpoints added:
  POST /query/langchain   → LangChain RAG pipeline
  POST /query/agent       → LangGraph autonomous agent
  POST /query/structured  → Pydantic structured output
  POST /query/cot         → Chain-of-thought prompting
  GET  /health            → includes W&B status
  GET  /techniques        → lists available prompt techniques
"""

import sys
import asyncio

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import json
import re
import secrets
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from config import settings
from feedback.collector import FeedbackCollector, init_db
from generation.errors import LLMError, is_rate_limited, to_llm_error
from generation.generator import RAGGenerator
from generation.prompt_engineer import PromptEngineer
from ingestion.chunker import TextChunker
from ingestion.parser import DocumentParser
from retrieval.embedder import GeminiEmbedder
from retrieval.retriever import Retriever
from retrieval.vector_store import VectorStore


# ── Private workspaces ────────────────────────────────────────────────────
# Each browser session sends a random X-Workspace-Id. Documents are stored and
# searched only within that workspace, and expire DOC_TTL_HOURS after upload.

_WORKSPACE_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
CLEANUP_INTERVAL_SECONDS = 600


def workspace_id(x_workspace_id: str = Header(..., alias="X-Workspace-Id")) -> str:
    if not _WORKSPACE_RE.fullmatch(x_workspace_id):
        raise HTTPException(400, "X-Workspace-Id must be 16-64 letters, digits, '-' or '_'")
    return x_workspace_id


async def _cleanup_expired() -> int:
    deleted = await asyncio.to_thread(app.state.vector_store.delete_expired)
    if deleted:
        app.state.retriever.invalidate_bm25()
    return deleted


async def _cleanup_loop() -> None:
    while True:
        await asyncio.sleep(CLEANUP_INTERVAL_SECONDS)
        try:
            await _cleanup_expired()
        except Exception as e:  # never let the loop die
            logger.warning(f"Periodic cleanup failed: {e}")


# ── App lifespan ──────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Multimodal RAG API (upgraded)...")
    await init_db()

    app.state.parser      = DocumentParser()
    app.state.chunker     = TextChunker()
    app.state.embedder    = GeminiEmbedder()
    app.state.vector_store = VectorStore()
    app.state.retriever   = Retriever(app.state.embedder, app.state.vector_store)
    app.state.generator   = RAGGenerator()
    app.state.prompt_engineer = PromptEngineer()
    app.state.feedback    = FeedbackCollector()

    # Init W&B tracker (gracefully disabled if no API key)
    try:
        from tracking.wandb_tracker import tracker
        app.state.tracker = tracker
        logger.info(f"W&B tracking: {'enabled' if tracker.enabled else 'disabled'}")
    except Exception:
        app.state.tracker = None

    app.state.vector_store.create_collection()
    try:
        await _cleanup_expired()
    except Exception as e:
        logger.warning(f"Startup cleanup failed: {e}")
    cleanup_task = asyncio.create_task(_cleanup_loop())
    logger.success("API ready!")
    yield
    cleanup_task.cancel()
    logger.info("Shutting down...")


app = FastAPI(
    title="DocIQ — Multimodal RAG API (Upgraded)",
    description="RAG + LangChain + LangGraph Agent + Structured Output + W&B",
    version="2.0.0",
    lifespan=lifespan,
)


@app.exception_handler(LLMError)
async def llm_error_handler(request, exc: LLMError):
    """Every query mode reports a failed Gemini call the same way: short message, 429 or 503."""
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request/Response models ───────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    use_hyde: bool = True
    use_rerank: bool = True
    use_hybrid: bool = True
    top_k: Optional[int] = None


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    rating: int
    correction: Optional[str] = None
    chunk_ids: Optional[list[str]] = None
    session_id: Optional[str] = None


# ── Helper: track query to W&B ────────────────────────────────────────────

def _track(app, question, chunks, start_time, answer=""):
    try:
        if app.state.tracker:
            app.state.tracker.log_query(
                question=question,
                chunks=chunks,
                latency_ms=(time.time() - start_time) * 1000,
                answer_length=len(answer),
            )
    except Exception:
        pass


# ── Core endpoints ────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    tracker_status = "disabled"
    if hasattr(app.state, "tracker") and app.state.tracker:
        tracker_status = "enabled" if app.state.tracker.enabled else "no_api_key"
    return {
        "status":         "healthy",
        "chunks_indexed": app.state.vector_store.count(),
        "model":          settings.gemini_model,
        "embed_model":    settings.gemini_embed_model,
        "wandb":          tracker_status,
        "doc_ttl_hours":  settings.doc_ttl_hours,
        "version":        "2.3.0",
    }


@app.post("/ingest")
async def ingest(file: UploadFile = File(...), ws: str = Depends(workspace_id)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    file_bytes = await file.read()
    if len(file_bytes) > max_bytes:
        raise HTTPException(413, f"File too large (max {settings.max_upload_size_mb}MB)")

    try:
        start = time.time()
        logger.info(f"Ingesting: {file.filename}")

        raw_chunks = await asyncio.to_thread(app.state.parser.parse_bytes, file_bytes, file.filename)
        chunks     = await asyncio.to_thread(app.state.chunker.split, raw_chunks)
        
        # Free-tier rate limit protection: cap to 75 chunks to stay safely within Gemini's 100 RPM quota
        if len(chunks) > 75:
            logger.info(f"Capping {len(chunks)} chunks to top 75 chunks to protect Gemini API rate limit")
            chunks = chunks[:75]

        embedded   = await asyncio.to_thread(app.state.embedder.embed_chunks, chunks)
        count      = await asyncio.to_thread(app.state.vector_store.upsert, embedded, ws)

        # This workspace's BM25 keyword index is rebuilt on its next query.
        app.state.retriever.invalidate_bm25(ws)
        try:
            await _cleanup_expired()
        except Exception as e:
            logger.warning(f"Cleanup after ingest failed: {e}")

        # W&B tracking
        text_n  = sum(1 for c in chunks if c.chunk_type.value == "text")
        image_n = sum(1 for c in chunks if c.chunk_type.value == "image")
        table_n = sum(1 for c in chunks if c.chunk_type.value == "table")
        if app.state.tracker:
            app.state.tracker.log_ingest(
                filename=file.filename,
                n_text=text_n, n_image=image_n, n_table=table_n,
                n_chunks=count,
                latency_ms=(time.time() - start) * 1000,
            )

        doc_id = chunks[0].doc_id if chunks else "unknown"
        # Release memory immediately on low-RAM containers
        del raw_chunks, chunks, embedded, file_bytes
        import gc; gc.collect()

        return {
            "success":        True,
            "doc_id":         doc_id,
            "filename":       file.filename,
            "chunks_indexed": count,
            "breakdown":      {"text": text_n, "image": image_n, "table": table_n},
            "expires_in_hours": settings.doc_ttl_hours,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        if is_rate_limited(e):
            raise LLMError("The AI service is at its usage limit, so the document could not be indexed. "
                           "Please try again in a little while.", rate_limited=True) from e
        raise HTTPException(500, "Could not index this PDF. Check that it is a valid, unencrypted PDF and try again.")


def format_source_dict(c: dict) -> dict:
    """Format chunk metadata into rich source citation payload."""
    score = c.get("score")
    if score is not None:
        try:
            score = round(float(score), 3)
        except (ValueError, TypeError):
            score = None
    return {
        "chunk_id": str(c.get("chunk_id", ""))[:8],
        "full_chunk_id": str(c.get("chunk_id", "")),
        "doc_id": str(c.get("doc_id", "")),
        "filename": c.get("filename", "Document"),
        "page": c.get("page_number", 1),
        "type": c.get("chunk_type", "text"),
        "snippet": str(c.get("content", "")).strip()[:200],
        "content": str(c.get("content", "")).strip(),
        "image_b64": c.get("image_b64"),
        "score": score,
        "metadata": c.get("metadata", {}),
    }


@app.post("/query/sync")
async def query_sync(request: QueryRequest, ws: str = Depends(workspace_id)):
    """Standard RAG query — custom HyDE + Qdrant pipeline."""
    start = time.time()
    chunks = await asyncio.to_thread(
        app.state.retriever.retrieve,
        question=request.question,
        workspace_id=ws,
        use_hyde=request.use_hyde,
        rerank=request.use_rerank,
        use_hybrid=request.use_hybrid,
        top_k=request.top_k,
    )
    if not chunks:
        return {"answer": "No relevant documents found.", "sources": []}

    answer = await asyncio.to_thread(app.state.generator.generate, request.question, chunks)
    _track(app, request.question, chunks, start, answer)

    return {
        "answer":  answer,
        "sources": [format_source_dict(c) for c in chunks],
        "mode": "custom",
    }


# ── NEW: LangChain endpoint ───────────────────────────────────────────────

@app.post("/query/langchain")
async def query_langchain(request: QueryRequest, ws: str = Depends(workspace_id)):
    """
    LangChain LCEL pipeline (retriever -> prompt -> Gemini -> parser) over the
    same hybrid retriever, scoped to the workspace.
    """
    try:
        from retrieval.langchain_retriever import build_langchain_rag, run_langchain_query
    except ImportError as e:
        raise HTTPException(501, f"LangChain not installed: {e}")

    start = time.time()
    try:
        chain = build_langchain_rag(
            retriever=app.state.retriever,
            workspace_id=ws,
            top_k=request.top_k or settings.top_k_rerank,
        )
        result = await asyncio.to_thread(run_langchain_query, chain, request.question)
    except Exception as e:
        logger.error(f"LangChain query failed: {e}")
        raise to_llm_error(e) from e
    _track(app, request.question, [], start, result["answer"])
    return result


# ── NEW: LangGraph agent endpoint ─────────────────────────────────────────

@app.post("/query/agent")
async def query_agent(request: QueryRequest, ws: str = Depends(workspace_id)):
    """
    LangGraph autonomous agent.
    The agent decides whether to search documents, search the web,
    or calculate — based on the question.
    """
    try:
        from agents.dociq_agent import run_agent
    except ImportError as e:
        raise HTTPException(501, f"LangGraph not installed: {e}")

    start = time.time()
    # run_agent raises LLMError (handled above) if Gemini fails.
    answer = await asyncio.to_thread(run_agent, request.question, ws, app.state.retriever)
    _track(app, request.question, [], start, answer)
    return {
        "answer": answer,
        "mode":   "agent",
        "note":   "Agent autonomously chose which tools to use",
    }


# ── NEW: Structured output endpoint ──────────────────────────────────────

@app.post("/query/structured")
async def query_structured(request: QueryRequest, ws: str = Depends(workspace_id)):
    """
    Returns a structured Pydantic response with:
    - answer (str)
    - confidence (float 0-1)
    - citations (list of chunk_ids)
    - needs_more_context (bool)
    - reasoning (str)
    """
    start = time.time()
    chunks = await asyncio.to_thread(
        app.state.retriever.retrieve,
        question=request.question,
        workspace_id=ws,
        use_hyde=request.use_hyde,
        rerank=request.use_rerank,
        use_hybrid=request.use_hybrid,
        top_k=request.top_k,
    )
    if not chunks:
        return {
            "answer": "No relevant documents found.",
            "confidence": None,
            "citations": [],
            "needs_more_context": True,
            "reasoning": "No chunks retrieved from vector store.",
        }

    result = await asyncio.to_thread(app.state.prompt_engineer.generate_structured, request.question, chunks)
    _track(app, request.question, chunks, start, result.answer)

    return result.model_dump()


# ── NEW: Chain-of-Thought endpoint ────────────────────────────────────────

@app.post("/query/cot")
async def query_cot(request: QueryRequest, ws: str = Depends(workspace_id)):
    """
    Chain-of-thought prompting.
    Forces the model to reason step-by-step before answering.
    Better for complex multi-step questions.
    """
    start = time.time()
    chunks = await asyncio.to_thread(
        app.state.retriever.retrieve,
        question=request.question,
        workspace_id=ws,
        use_hyde=request.use_hyde,
        rerank=request.use_rerank,
        use_hybrid=request.use_hybrid,
        top_k=request.top_k,
    )
    if not chunks:
        return {"answer": "No relevant documents found.", "mode": "cot"}

    answer = await asyncio.to_thread(app.state.prompt_engineer.generate_cot, request.question, chunks)
    _track(app, request.question, chunks, start, answer)

    return {
        "answer": answer,
        "mode":   "chain_of_thought",
        "sources": [format_source_dict(c) for c in chunks],
    }


# ── Existing endpoints (unchanged) ────────────────────────────────────────

@app.post("/query")
async def query_stream(request: QueryRequest, ws: str = Depends(workspace_id)):
    """Streaming SSE endpoint with JSON packets to preserve newlines and structure."""
    async def token_stream():
        start = time.time()
        full_tokens = []
        try:
            chunks = await asyncio.to_thread(
                app.state.retriever.retrieve,
                question=request.question,
                workspace_id=ws,
                use_hyde=request.use_hyde,
                rerank=request.use_rerank,
                use_hybrid=request.use_hybrid,
                top_k=request.top_k,
            )
            if not chunks:
                yield json.dumps({"token": "No relevant documents found."})
                yield json.dumps({"done": True})
                return

            gen = app.state.generator.generate_stream(request.question, chunks)
            for token in gen:
                if token:
                    full_tokens.append(token)
                    yield json.dumps({"token": token})

            sources = [format_source_dict(c) for c in chunks]
            yield json.dumps({"sources": sources})
            yield json.dumps({"done": True})
            _track(app, request.question, chunks, start, "".join(full_tokens))
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            yield json.dumps({"token": "\n\n" + str(to_llm_error(e))})
            yield json.dumps({"done": True})

    return EventSourceResponse(token_stream())


@app.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    if request.rating not in (1, -1):
        raise HTTPException(400, "Rating must be 1 or -1")
    feedback_id = await app.state.feedback.save_feedback(
        question=request.question, answer=request.answer,
        rating=request.rating, correction=request.correction,
        chunk_ids=request.chunk_ids, session_id=request.session_id,
    )
    if app.state.tracker:
        app.state.tracker.log_feedback(
            question=request.question, rating=request.rating,
            has_correction=bool(request.correction),
        )
    return {"success": True, "feedback_id": feedback_id}


@app.get("/documents")
async def list_documents(ws: str = Depends(workspace_id)):
    docs = await asyncio.to_thread(app.state.vector_store.list_documents, ws)
    return {"documents": docs, "total": len(docs), "ttl_hours": settings.doc_ttl_hours}


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str, ws: str = Depends(workspace_id)):
    await asyncio.to_thread(app.state.vector_store.delete_document, doc_id, ws)
    app.state.retriever.invalidate_bm25(ws)
    return {"success": True, "doc_id": doc_id}


@app.get("/documents/{doc_id}/insights")
async def get_document_insights(doc_id: str, ws: str = Depends(workspace_id)):
    """Generate executive summary, cheat sheet definitions, and practice quiz from document chunks."""
    # Matches by doc_id or filename, only within this workspace.
    chunks = await asyncio.to_thread(app.state.vector_store.get_document_chunks, doc_id, ws, 20)
    if not chunks:
        raise HTTPException(404, f"Document '{doc_id}' not found or has no chunks")

    filename = chunks[0].get("filename", "Document")
    context_text = "\n\n---\n\n".join(
        f"[p.{c.get('page_number', '?')}] {c.get('content', '')[:1000]}"
        for c in chunks[:15]
    )

    prompt = f"""You are DocIQ, an elite document intelligence analyst.
Analyze the following excerpts from "{filename}" and generate structured learning and executive insights.

CONTEXT:
{context_text}

OUTPUT FORMAT (in valid JSON only, no markdown codeblocks, just raw JSON):
{{
  "filename": "{filename}",
  "summary": "A 3-bullet concise executive summary covering the main purpose, scope, and key takeaways.",
  "key_concepts": [
    {{"term": "Key Concept 1", "definition": "Crisp 1-2 sentence definition or rule based on context"}},
    {{"term": "Key Concept 2", "definition": "Crisp 1-2 sentence definition or rule based on context"}},
    {{"term": "Key Concept 3", "definition": "Crisp 1-2 sentence definition or rule based on context"}}
  ],
  "practice_quiz": [
    {{"question": "Practice or interview question 1", "answer": "Clear, direct answer explaining the concept", "hint": "Short clue"}},
    {{"question": "Practice or interview question 2", "answer": "Clear, direct answer explaining the concept", "hint": "Short clue"}},
    {{"question": "Practice or interview question 3", "answer": "Clear, direct answer explaining the concept", "hint": "Short clue"}}
  ]
}}"""

    try:
        import google.generativeai as genai
        model = genai.GenerativeModel(f"models/{settings.gemini_model}")
        resp = await asyncio.to_thread(
            model.generate_content,
            prompt,
            generation_config={"response_mime_type": "application/json"}
        )
        return json.loads(resp.text)
    except Exception as e:
        logger.error(f"Failed to generate insights: {e}")
        return {
            "filename": filename,
            "summary": f"Document {filename} contains {len(chunks)} indexed semantic chunks.",
            "key_concepts": [
                {"term": "Core Document Content", "definition": f"Extracted from {filename}."}
            ],
            "practice_quiz": [
                {"question": f"What are the main topics discussed in {filename}?", "answer": "Refer to the indexed sections in chat.", "hint": "Ask in chat"}
            ]
        }


@app.get("/documents/{doc_id_or_filename}/page/{page_number}")
async def get_document_page(doc_id_or_filename: str, page_number: int, ws: str = Depends(workspace_id)):
    """Retrieve all content, tables, and images extracted from a specific document page."""
    chunks = await asyncio.to_thread(app.state.vector_store.get_page_chunks, doc_id_or_filename, page_number, ws)
    if not chunks:
        raise HTTPException(404, f"No content found for '{doc_id_or_filename}' on page {page_number}")
    filename = chunks[0].get("filename", "Document")
    doc_id = chunks[0].get("doc_id", doc_id_or_filename)
    return {
        "doc_id": doc_id,
        "filename": filename,
        "page_number": page_number,
        "chunks_count": len(chunks),
        "chunks": [format_source_dict(c) for c in chunks],
    }


@app.delete("/documents/all/clear")
async def clear_my_documents(ws: str = Depends(workspace_id)):
    """Delete every document in the caller's own workspace."""
    await asyncio.to_thread(app.state.vector_store.delete_workspace, ws)
    app.state.retriever.invalidate_bm25(ws)
    return {"success": True, "message": "Your documents were cleared"}


@app.delete("/admin/clear-all")
async def admin_clear_all(x_admin_token: str = Header("", alias="X-Admin-Token")):
    """Wipe every workspace. Disabled unless ADMIN_TOKEN is set; requires that token."""
    if not settings.admin_token or not secrets.compare_digest(x_admin_token, settings.admin_token):
        raise HTTPException(403, "Forbidden")
    await asyncio.to_thread(app.state.vector_store.delete_all)
    app.state.retriever.invalidate_bm25()
    return {"success": True, "message": "All workspaces cleared"}


@app.get("/stats")
async def get_stats(ws: str = Depends(workspace_id)):
    feedback_stats = await app.state.feedback.get_stats()
    docs = await asyncio.to_thread(app.state.vector_store.list_documents, ws)
    return {
        "chunks_indexed": await asyncio.to_thread(app.state.vector_store.count, ws),
        "documents":      len(docs),
        **feedback_stats,
    }


@app.get("/techniques")
async def list_techniques():
    """List all available query modes."""
    return {
        "modes": [
            {"endpoint": "/query/sync",       "name": "Custom RAG",       "description": "HyDE + Qdrant + Gemini reranking"},
            {"endpoint": "/query/langchain",  "name": "LangChain RAG",    "description": "LangChain LCEL pipeline"},
            {"endpoint": "/query/agent",      "name": "LangGraph Agent",  "description": "Autonomous ReAct agent with 3 tools"},
            {"endpoint": "/query/structured", "name": "Structured Output","description": "Pydantic response with confidence score"},
            {"endpoint": "/query/cot",        "name": "Chain-of-Thought", "description": "Step-by-step reasoning before answer"},
            {"endpoint": "/query",            "name": "Streaming",        "description": "Token-by-token SSE streaming"},
        ]
    }
