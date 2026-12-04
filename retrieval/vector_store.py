# """retrieval/vector_store.py — fixed for qdrant-client >= 1.7 (query_points API)"""
# from loguru import logger
# from qdrant_client import QdrantClient
# from qdrant_client.models import (
#     Distance, FieldCondition, Filter,
#     MatchValue, PointStruct, VectorParams,
# )
# from config import settings


# class VectorStore:
#     def __init__(self):
#         self.client     = QdrantClient(":memory:")
#         self.collection = settings.qdrant_collection
#         self.dim        = settings.embedding_dim
#         self._created   = False

#     def create_collection(self, recreate: bool = True) -> None:
#         if self._created and not recreate:
#             logger.info(f"Collection '{self.collection}' already exists (in-memory)")
#             return
#         try:
#             self.client.delete_collection(self.collection)
#         except Exception:
#             pass
#         self.client.create_collection(
#             collection_name=self.collection,
#             vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
#         )
#         self._created = True
#         logger.success(f"In-memory collection '{self.collection}' ready (dim={self.dim})")

#     def upsert(self, chunks_with_embeddings: list) -> int:
#         if not chunks_with_embeddings:
#             return 0
#         if not self._created:
#             self.create_collection()
#         points = []
#         for chunk, embedding in chunks_with_embeddings:
#             point_id = int(chunk.chunk_id[:8], 16)
#             points.append(PointStruct(
#                 id=point_id,
#                 vector=list(embedding),
#                 payload={
#                     "chunk_id":    chunk.chunk_id,
#                     "doc_id":      chunk.doc_id,
#                     "filename":    chunk.filename,
#                     "page_number": chunk.page_number,
#                     "chunk_type":  chunk.chunk_type.value,
#                     "content":     chunk.content,
#                     "has_image":   chunk.image_b64 is not None,
#                     "metadata":    chunk.metadata,
#                 },
#             ))
#         for i in range(0, len(points), 100):
#             self.client.upsert(
#                 collection_name=self.collection,
#                 points=points[i:i+100],
#                 wait=True,
#             )
#         logger.success(f"Upserted {len(points)} chunks (in-memory)")
#         return len(points)

#     def search(self, query_embedding: list, top_k: int = None,
#                filter_doc_id: str = None, filter_chunk_type: str = None) -> list:
#         if not self._created:
#             return []
#         top_k = top_k or settings.top_k_retrieval

#         must = []
#         if filter_doc_id:
#             must.append(FieldCondition(key="doc_id",      match=MatchValue(value=filter_doc_id)))
#         if filter_chunk_type:
#             must.append(FieldCondition(key="chunk_type",  match=MatchValue(value=filter_chunk_type)))
#         query_filter = Filter(must=must) if must else None

#         # Support both old and new Qdrant client API
#         try:
#             # New API (>= 1.7): query_points
#             results = self.client.query_points(
#                 collection_name=self.collection,
#                 query=list(query_embedding),
#                 limit=top_k,
#                 query_filter=query_filter,
#                 with_payload=True,
#             ).points
#             return [{**h.payload, "score": h.score} for h in results]
#         except AttributeError:
#             # Old API: search
#             results = self.client.search(
#                 collection_name=self.collection,
#                 query_vector=list(query_embedding),
#                 limit=top_k,
#                 query_filter=query_filter,
#                 with_payload=True,
#             )
#             return [{**h.payload, "score": h.score} for h in results]

#     def delete_document(self, doc_id: str) -> None:
#         if not self._created:
#             return
#         self.client.delete(
#             collection_name=self.collection,
#             points_selector=Filter(
#                 must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
#             ),
#         )

#     def count(self) -> int:
#         if not self._created:
#             return 0
#         return self.client.count(collection_name=self.collection).count

#     def list_documents(self) -> list:
#         if not self._created:
#             return []
#         seen   = {}
#         offset = None
#         while True:
#             results, offset = self.client.scroll(
#                 collection_name=self.collection,
#                 limit=100, offset=offset,
#                 with_payload=["doc_id", "filename"],
#             )
#             for p in results:
#                 did = p.payload["doc_id"]
#                 if did not in seen:
#                     seen[did] = p.payload["filename"]
#             if offset is None:
#                 break
#         return [{"doc_id": k, "filename": v} for k, v in seen.items()]




"""
retrieval/vector_store.py

Qdrant vector store for DocIQ, with private per-user workspaces.

Every chunk is stored with:
  workspace_id  random ID of the browser session that uploaded it
  uploaded_at   Unix time of the upload

Every read filters on both, so a user only ever sees their own documents, and
documents stop being visible DOC_TTL_HOURS after upload. `delete_expired()` then
removes them from Qdrant to free storage.

Qdrant Cloud runs collections in strict mode, which rejects filters on fields
without a payload index, so `create_collection()` creates the indexes it needs.
"""

import time
import uuid

from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    IsEmptyCondition,
    MatchValue,
    PayloadField,
    PayloadSchemaType,
    PointStruct,
    Range,
    VectorParams,
)

from config import settings

# Fields that are filtered on, and the index type each one needs.
PAYLOAD_INDEXES = {
    "workspace_id": PayloadSchemaType.KEYWORD,
    "doc_id": PayloadSchemaType.KEYWORD,
    "filename": PayloadSchemaType.KEYWORD,
    "chunk_type": PayloadSchemaType.KEYWORD,
    "page_number": PayloadSchemaType.INTEGER,
    "uploaded_at": PayloadSchemaType.INTEGER,
}

# Namespace for deterministic point IDs (uuid5 of workspace + chunk).
_POINT_NAMESPACE = uuid.UUID("0b0f5a4e-6d1c-4c8e-9a51-6f2a8d4c3e10")


def point_id_for(workspace_id: str, chunk_id: str) -> str:
    """Unique per workspace and per chunk, so two users uploading the same PDF never collide."""
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{workspace_id}:{chunk_id}"))


class VectorStore:

    def __init__(self):
        if getattr(settings, "qdrant_url", None):
            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
            )
            logger.info(f"Qdrant client initialized (Cloud/URL): {settings.qdrant_url}")
        else:
            self.host = getattr(settings, "qdrant_host", "localhost")
            self.port = getattr(settings, "qdrant_port", 6333)
            self.client = QdrantClient(
                host=self.host,
                port=self.port,
                api_key=getattr(settings, "qdrant_api_key", None) or None,
            )
            logger.info(f"Qdrant client initialized: http://{self.host}:{self.port}")

        self.collection = settings.qdrant_collection
        self.dim = settings.embedding_dim
        self.ttl_seconds = int(float(settings.doc_ttl_hours) * 3600)
        self._created = False

    # ── Collection and indexes ───────────────────────────────────────────

    def create_collection(self, recreate: bool = False) -> None:
        """Create the collection if missing (never deletes data unless recreate=True)."""
        try:
            existing = {c.name for c in self.client.get_collections().collections}
            if self.collection in existing and recreate:
                logger.warning(f"Recreating Qdrant collection '{self.collection}'...")
                self.client.delete_collection(collection_name=self.collection)
                existing.discard(self.collection)

            if self.collection not in existing:
                self.client.create_collection(
                    collection_name=self.collection,
                    vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
                )
            self._ensure_payload_indexes()
            self._created = True
            logger.success(f"Qdrant collection '{self.collection}' ready (dim={self.dim})")
        except Exception as e:
            logger.error(f"Failed to create/check Qdrant collection: {e}")
            raise

    def _ensure_payload_indexes(self) -> None:
        try:
            info = self.client.get_collection(collection_name=self.collection)
            present = set((info.payload_schema or {}).keys())
        except Exception:
            present = set()
        for field, schema in PAYLOAD_INDEXES.items():
            if field in present:
                continue
            self.client.create_payload_index(
                collection_name=self.collection,
                field_name=field,
                field_schema=schema,
                wait=True,
            )
            logger.info(f"Created payload index on '{field}' ({schema.value})")

    def _ready(self) -> bool:
        if not self._created:
            try:
                self.create_collection(recreate=False)
            except Exception:
                return False
        return True

    # ── Filters ──────────────────────────────────────────────────────────

    def _cutoff(self, now: float | None = None) -> int:
        return int((now if now is not None else time.time()) - self.ttl_seconds)

    def _workspace_filter(self, workspace_id: str, extra: list | None = None, should: list | None = None) -> Filter:
        """Only this workspace's chunks that have not expired yet."""
        if not workspace_id:
            raise ValueError("workspace_id is required")
        must = [
            FieldCondition(key="workspace_id", match=MatchValue(value=workspace_id)),
            FieldCondition(key="uploaded_at", range=Range(gte=self._cutoff())),
        ]
        if extra:
            must.extend(extra)
        return Filter(must=must, should=should or None)

    @staticmethod
    def _doc_match(doc_id_or_filename: str) -> list:
        return [
            FieldCondition(key="doc_id", match=MatchValue(value=doc_id_or_filename)),
            FieldCondition(key="filename", match=MatchValue(value=doc_id_or_filename)),
        ]

    def _scroll(self, scroll_filter: Filter, limit: int, with_payload=True) -> list[dict]:
        out: list[dict] = []
        offset = None
        while len(out) < limit:
            results, offset = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=scroll_filter,
                limit=min(256, limit - len(out)),
                offset=offset,
                with_payload=with_payload,
                with_vectors=False,
            )
            out.extend(dict(p.payload or {}) for p in results)
            if offset is None or not results:
                break
        return out

    # ── Writes ───────────────────────────────────────────────────────────

    def upsert(self, chunks_with_embeddings: list, workspace_id: str = "local") -> int:
        """Store chunks for one workspace, stamped with the upload time."""
        if not chunks_with_embeddings:
            logger.warning("No chunks with embeddings to upsert.")
            return 0
        if not self._created:
            self.create_collection(recreate=False)

        uploaded_at = int(time.time())
        points = []
        for chunk, embedding in chunks_with_embeddings:
            try:
                points.append(
                    PointStruct(
                        id=point_id_for(workspace_id, chunk.chunk_id),
                        vector=list(embedding),
                        payload={
                            "workspace_id": workspace_id,
                            "uploaded_at": uploaded_at,
                            "chunk_id": chunk.chunk_id,
                            "doc_id": chunk.doc_id,
                            "filename": chunk.filename,
                            "page_number": chunk.page_number,
                            "chunk_type": chunk.chunk_type.value,
                            "content": chunk.content,
                            "has_image": chunk.image_b64 is not None,
                            "image_b64": chunk.image_b64 or None,
                            "metadata": chunk.metadata,
                        },
                    )
                )
            except Exception as e:
                logger.error(f"Failed to prepare chunk {getattr(chunk, 'chunk_id', 'unknown')}: {e}")

        if not points:
            logger.warning("No valid points were prepared for Qdrant.")
            return 0

        for i in range(0, len(points), 100):
            self.client.upsert(collection_name=self.collection, points=points[i:i + 100], wait=True)
        logger.success(f"Upserted {len(points)} chunks for workspace {workspace_id[:8]}")
        return len(points)

    def delete_document(self, doc_id: str, workspace_id: str) -> None:
        """Delete one document, only from this workspace."""
        if not self._ready():
            return
        self.client.delete(
            collection_name=self.collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[FieldCondition(key="workspace_id", match=MatchValue(value=workspace_id))],
                    should=self._doc_match(doc_id),
                )
            ),
            wait=True,
        )
        logger.success(f"Deleted document {doc_id[:12]} from workspace {workspace_id[:8]}")

    def delete_workspace(self, workspace_id: str) -> None:
        """Delete every document in one workspace."""
        if not self._ready():
            return
        self.client.delete(
            collection_name=self.collection,
            points_selector=FilterSelector(
                filter=Filter(must=[FieldCondition(key="workspace_id", match=MatchValue(value=workspace_id))])
            ),
            wait=True,
        )
        logger.success(f"Cleared workspace {workspace_id[:8]}")

    def delete_expired(self, now: float | None = None) -> int:
        """Remove chunks older than the TTL, plus legacy chunks stored before workspaces existed."""
        if not self._ready():
            return 0
        expired = Filter(
            should=[
                FieldCondition(key="uploaded_at", range=Range(lt=self._cutoff(now))),
                IsEmptyCondition(is_empty=PayloadField(key="workspace_id")),
                IsEmptyCondition(is_empty=PayloadField(key="uploaded_at")),
            ]
        )
        try:
            n = self.client.count(collection_name=self.collection, count_filter=expired, exact=True).count
            if n:
                self.client.delete(
                    collection_name=self.collection,
                    points_selector=FilterSelector(filter=expired),
                    wait=True,
                )
                logger.info(f"Deleted {n} expired chunks")
            return n
        except Exception as e:
            logger.error(f"Expired-chunk cleanup failed: {e}")
            return 0

    def delete_all(self) -> None:
        """Admin only: wipe the entire collection (every workspace)."""
        self.create_collection(recreate=True)

    # ── Reads (always scoped to a workspace) ─────────────────────────────

    def search(
        self,
        query_embedding: list,
        workspace_id: str,
        top_k: int = None,
        filter_doc_id: str = None,
        filter_chunk_type: str = None,
    ) -> list:
        """Cosine-similarity search over one workspace's live chunks."""
        if not query_embedding or not self._ready():
            return []
        extra = []
        if filter_doc_id:
            extra.append(FieldCondition(key="doc_id", match=MatchValue(value=filter_doc_id)))
        if filter_chunk_type:
            extra.append(FieldCondition(key="chunk_type", match=MatchValue(value=filter_chunk_type)))
        try:
            response = self.client.query_points(
                collection_name=self.collection,
                query=list(query_embedding),
                limit=top_k or settings.top_k_retrieval,
                query_filter=self._workspace_filter(workspace_id, extra),
                with_payload=True,
            )
            results = [{**(p.payload or {}), "score": p.score} for p in response.points]
            logger.info(f"Qdrant search returned {len(results)} results")
            return results
        except Exception as e:
            logger.error(f"Qdrant query failed: {e}")
            return []

    def count(self, workspace_id: str | None = None) -> int:
        """Total chunks stored, or one workspace's live chunks."""
        if not self._ready():
            return 0
        try:
            if workspace_id:
                return self.client.count(
                    collection_name=self.collection,
                    count_filter=self._workspace_filter(workspace_id),
                    exact=True,
                ).count
            return self.client.count(collection_name=self.collection).count
        except Exception as e:
            logger.error(f"Failed to count Qdrant points: {e}")
            return 0

    def list_documents(self, workspace_id: str) -> list:
        """This workspace's documents, with when each one expires."""
        if not self._ready():
            return []
        try:
            chunks = self._scroll(
                self._workspace_filter(workspace_id),
                limit=10_000,
                with_payload=["doc_id", "filename", "uploaded_at"],
            )
        except Exception as e:
            logger.error(f"Failed to list Qdrant documents: {e}")
            return []
        docs: dict[str, dict] = {}
        for c in chunks:
            doc_id = c.get("doc_id")
            if not doc_id:
                continue
            uploaded_at = int(c.get("uploaded_at") or 0)
            d = docs.setdefault(doc_id, {"doc_id": doc_id, "filename": c.get("filename"), "uploaded_at": uploaded_at})
            d["uploaded_at"] = max(d["uploaded_at"], uploaded_at)
        for d in docs.values():
            d["expires_at"] = d["uploaded_at"] + self.ttl_seconds
        return sorted(docs.values(), key=lambda d: d["uploaded_at"])

    def get_all_chunks(self, workspace_id: str, limit: int = 10000) -> list[dict]:
        """This workspace's chunk payloads, for its BM25 keyword index."""
        if not self._ready():
            return []
        try:
            return self._scroll(self._workspace_filter(workspace_id), limit=limit)
        except Exception as e:
            logger.error(f"Failed to scroll workspace chunks: {e}")
            return []

    def get_document_chunks(self, doc_id_or_filename: str, workspace_id: str, limit: int = 30) -> list[dict]:
        if not self._ready():
            return []
        try:
            return self._scroll(
                self._workspace_filter(workspace_id, should=self._doc_match(doc_id_or_filename)),
                limit=limit,
            )
        except Exception as e:
            logger.error(f"Failed to fetch chunks for {doc_id_or_filename}: {e}")
            return []

    def get_page_chunks(self, doc_id_or_filename: str, page_number: int, workspace_id: str) -> list[dict]:
        if not self._ready():
            return []
        try:
            return self._scroll(
                self._workspace_filter(
                    workspace_id,
                    extra=[FieldCondition(key="page_number", match=MatchValue(value=int(page_number)))],
                    should=self._doc_match(doc_id_or_filename),
                ),
                limit=50,
            )
        except Exception as e:
            logger.error(f"Failed to fetch page chunks for {doc_id_or_filename} p.{page_number}: {e}")
            return []

    def health_check(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception as e:
            logger.error(f"Qdrant health check failed: {e}")
            return False
