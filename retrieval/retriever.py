"""
retrieval/retriever.py
──────────────────────
Hybrid Search Retriever for DocIQ:
Combines Dense Vector Search (Qdrant) + Sparse Keyword Search (BM25)
using Reciprocal Rank Fusion (RRF) and optional Gemini Reranking.
"""

from __future__ import annotations
import json
import re
import threading
import time
from typing import Optional, List, Dict, Any
import google.generativeai as genai
from loguru import logger

from config import settings
from retrieval.embedder import GeminiEmbedder
from retrieval.vector_store import VectorStore
from retrieval.bm25_search import BM25Searcher, reciprocal_rank_fusion


class Retriever:
    def __init__(self, embedder: GeminiEmbedder, vector_store: VectorStore):
        self.embedder = embedder
        self.vector_store = vector_store

        genai.configure(api_key=settings.gemini_api_key, transport="rest")
        self.model = genai.GenerativeModel(f"models/{settings.gemini_model}")

        # One small BM25 index per workspace, built from that workspace's chunks on
        # first use and dropped when its documents change or after a few minutes.
        self._bm25_cache: Dict[str, tuple[float, BM25Searcher]] = {}
        self._bm25_lock = threading.Lock()
        self.bm25_cache_seconds = 300

        logger.info(f"Retriever ready — hybrid search active (model: {settings.gemini_model})")

    def invalidate_bm25(self, workspace_id: Optional[str] = None) -> None:
        """Forget a workspace's BM25 index (or all of them) after documents change."""
        with self._bm25_lock:
            if workspace_id is None:
                self._bm25_cache.clear()
            else:
                self._bm25_cache.pop(workspace_id, None)

    def _bm25_for(self, workspace_id: str) -> BM25Searcher:
        now = time.monotonic()
        with self._bm25_lock:
            cached = self._bm25_cache.get(workspace_id)
            if cached and now - cached[0] < self.bm25_cache_seconds:
                return cached[1]
            # Drop stale entries so memory stays bounded.
            for ws in [w for w, (t, _) in self._bm25_cache.items() if now - t >= self.bm25_cache_seconds]:
                del self._bm25_cache[ws]
        searcher = BM25Searcher(self.vector_store.get_all_chunks(workspace_id, limit=5000))
        with self._bm25_lock:
            self._bm25_cache[workspace_id] = (now, searcher)
        return searcher

    def retrieve(
        self,
        question: str,
        workspace_id: str,
        top_k: Optional[int] = None,
        use_hyde: bool = False,
        rerank: bool = False,
        use_hybrid: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve chunks from one workspace using Hybrid Search (Dense + BM25 with RRF).
        """
        if not workspace_id:
            raise ValueError("workspace_id is required")
        top_k = top_k or settings.top_k_rerank
        initial_k = settings.top_k_retrieval

        # --------------------------------------------------------
        # 1. Dense Vector Search (Qdrant)
        # --------------------------------------------------------
        query_emb = self._hyde_embed(question) if use_hyde else self.embedder.embed_query(question)
        dense_candidates = []
        if query_emb:
            try:
                dense_candidates = self.vector_store.search(
                    query_embedding=query_emb,
                    workspace_id=workspace_id,
                    top_k=initial_k,
                )
            except Exception as e:
                logger.error(f"Dense vector search failed: {e}")

        # --------------------------------------------------------
        # 2. Sparse Keyword Search (BM25)
        # --------------------------------------------------------
        bm25 = self._bm25_for(workspace_id) if use_hybrid else None
        if bm25 is not None and bm25.chunks:
            cutoff = time.time() - self.vector_store.ttl_seconds
            bm25_candidates = [
                c for c in bm25.search(query=question, top_k=initial_k)
                if int(c.get("uploaded_at") or 0) >= cutoff
            ]

            # ----------------------------------------------------
            # 3. Reciprocal Rank Fusion (RRF)
            # ----------------------------------------------------
            candidates = reciprocal_rank_fusion(
                dense_results=dense_candidates,
                bm25_results=bm25_candidates,
                top_k=initial_k,
                rrf_k=60,
            )
            logger.info(
                f"Hybrid RRF: {len(dense_candidates)} dense + {len(bm25_candidates)} BM25 "
                f"-> {len(candidates)} fused candidates"
            )
        else:
            candidates = dense_candidates

        if not candidates:
            logger.warning("No candidates retrieved from vector store or BM25")
            return []

        # --------------------------------------------------------
        # 4. Optional Gemini Reranker
        # --------------------------------------------------------
        if rerank and len(candidates) > top_k:
            return self._rerank(question, candidates, top_k)

        return candidates[:top_k]

    def _hyde_embed(self, question: str) -> list:
        try:
            resp = self.model.generate_content(
                f"Write a 2-sentence factual answer to: {question}",
                request_options={"timeout": 15},
            )
            return self.embedder.embed_query(resp.text.strip())
        except Exception as e:
            logger.warning(f"HyDE failed, falling back to direct embed: {e}")
            return self.embedder.embed_query(question)

    def _rerank(self, question: str, candidates: list, top_k: int) -> list:
        try:
            texts = [
                f"[{i}] {c.get('chunk_type', 'text')} p.{c.get('page_number', '?')}\n{str(c.get('content', ''))[:300]}"
                for i, c in enumerate(candidates)
            ]
            prompt = (
                f"Question: {question}\nRate each 0-10 for relevance. "
                f"Reply ONLY as JSON array e.g. [8,3,9]\n\n" + "\n\n".join(texts)
            )
            resp = self.model.generate_content(prompt, request_options={"timeout": 15})
            match = re.search(r"\[[\d\s,\.]+\]", resp.text)
            if not match:
                return candidates[:top_k]
            scores = json.loads(match.group())
            for i, c in enumerate(candidates):
                c["rerank_score"] = scores[i] if i < len(scores) else 0.0
            return sorted(candidates, key=lambda x: x.get("rerank_score", 0), reverse=True)[:top_k]
        except Exception as e:
            logger.warning(f"Reranking failed: {e}")
            return candidates[:top_k]
