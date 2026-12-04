"""
Private workspaces and automatic expiry, tested against a real Qdrant.

The collection is put in strict mode (filters on unindexed fields are rejected),
matching Qdrant Cloud, so a missing payload index fails here the same way it
would in production.

Run a local Qdrant first, e.g.:
    docker run -d -p 6335:6333 qdrant/qdrant
    QDRANT_TEST_URL=http://localhost:6335 pytest tests/test_workspaces.py -v
Skipped automatically when no Qdrant is reachable.
"""

import os
import time
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

QDRANT_TEST_URL = os.getenv("QDRANT_TEST_URL", "http://localhost:6335")
DIM = 8


def _qdrant_available() -> bool:
    try:
        import httpx

        return httpx.get(f"{QDRANT_TEST_URL}/readyz", timeout=2).status_code == 200
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _qdrant_available(), reason=f"no Qdrant at {QDRANT_TEST_URL}")


@pytest.fixture
def store():
    from qdrant_client import QdrantClient
    from qdrant_client.models import StrictModeConfig

    from config import settings
    from retrieval.vector_store import VectorStore

    collection = f"test_ws_{uuid.uuid4().hex[:8]}"
    with patch.object(settings, "qdrant_url", QDRANT_TEST_URL), \
         patch.object(settings, "qdrant_api_key", ""), \
         patch.object(settings, "qdrant_collection", collection), \
         patch.object(settings, "embedding_dim", DIM), \
         patch.object(settings, "doc_ttl_hours", 2.0):
        vs = VectorStore()
        vs.create_collection()
        vs.client.update_collection(
            collection_name=collection,
            strict_mode_config=StrictModeConfig(
                enabled=True, unindexed_filtering_retrieve=False, unindexed_filtering_update=False
            ),
        )
        yield vs
        QdrantClient(url=QDRANT_TEST_URL).delete_collection(collection)


def _chunks(doc_id: str, filename: str, texts: list[str]):
    from ingestion.parser import ChunkType, DocumentChunk

    out = []
    for i, text in enumerate(texts):
        base = uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}-{i // 2}").hex
        # Two "split" chunks share a parent prefix, like TextChunker produces.
        chunk_id = f"{base}-split{i % 2}"
        vec = [0.0] * DIM
        vec[i % DIM] = 1.0
        out.append(
            (
                DocumentChunk(
                    chunk_id=chunk_id, doc_id=doc_id, filename=filename,
                    page_number=1 + i // 2, chunk_type=ChunkType.TEXT, content=text,
                ),
                vec,
            )
        )
    return out


ALICE = "alice-0000-workspace-aaaa"
BOB = "bob-00000-workspace-bbbb"
TEXTS = ["Kafka uses partitions", "Consumers form groups", "Offsets are committed", "Brokers store logs"]


def test_same_pdf_in_two_workspaces_is_stored_twice_and_split_chunks_do_not_collide(store):
    assert store.upsert(_chunks("same-hash", "kafka.pdf", TEXTS), ALICE) == 4
    assert store.upsert(_chunks("same-hash", "kafka.pdf", TEXTS), BOB) == 4
    assert store.count() == 8  # nothing overwritten
    assert store.count(ALICE) == 4 and store.count(BOB) == 4


def test_users_only_see_and_search_their_own_documents(store):
    store.upsert(_chunks("doc-a", "alice-private.pdf", TEXTS), ALICE)
    store.upsert(_chunks("doc-b", "bob-private.pdf", TEXTS), BOB)

    assert [d["filename"] for d in store.list_documents(ALICE)] == ["alice-private.pdf"]
    assert [d["filename"] for d in store.list_documents(BOB)] == ["bob-private.pdf"]
    assert store.list_documents("nobody-000000000000") == []

    hits = store.search([1.0] + [0.0] * (DIM - 1), workspace_id=ALICE, top_k=10)
    assert hits and {h["filename"] for h in hits} == {"alice-private.pdf"}

    assert {c["filename"] for c in store.get_all_chunks(BOB)} == {"bob-private.pdf"}
    assert store.get_document_chunks("doc-a", BOB) == []  # Bob can't read Alice's doc by id
    assert store.get_document_chunks("alice-private.pdf", BOB) == []  # ...or by filename
    assert store.get_page_chunks("doc-a", 1, ALICE)
    assert store.get_page_chunks("doc-a", 1, BOB) == []


def test_delete_only_affects_the_callers_workspace(store):
    store.upsert(_chunks("same-hash", "kafka.pdf", TEXTS), ALICE)
    store.upsert(_chunks("same-hash", "kafka.pdf", TEXTS), BOB)

    store.delete_document("same-hash", BOB)
    assert store.count(BOB) == 0
    assert store.count(ALICE) == 4

    store.upsert(_chunks("other", "other.pdf", TEXTS), BOB)
    store.delete_workspace(ALICE)
    assert store.count(ALICE) == 0 and store.count(BOB) == 4


def test_documents_vanish_after_ttl_and_cleanup_frees_storage(store):
    from qdrant_client.models import PointStruct

    store.upsert(_chunks("old", "old.pdf", TEXTS), ALICE)
    store.upsert(_chunks("new", "new.pdf", TEXTS[:2]), ALICE)
    # Age the "old" document past the 2 h TTL.
    old_ids = [p.id for p in store.client.scroll(store.collection, limit=100, with_payload=True)[0]
               if p.payload["doc_id"] == "old"]
    store.client.set_payload(store.collection, payload={"uploaded_at": int(time.time()) - 3 * 3600}, points=old_ids)
    # A chunk from before workspaces existed (no workspace_id / uploaded_at).
    store.client.upsert(store.collection, points=[
        PointStruct(id=str(uuid.uuid4()), vector=[0.5] * DIM, payload={"doc_id": "legacy", "content": "x"})
    ])

    # Expired documents disappear from every read immediately...
    assert [d["filename"] for d in store.list_documents(ALICE)] == ["new.pdf"]
    assert all(h["filename"] == "new.pdf" for h in store.search([1.0] + [0.0] * 7, workspace_id=ALICE))

    # ...and cleanup deletes them, plus legacy chunks, from Qdrant.
    assert store.delete_expired() == 4 + 1
    assert store.count() == 2
    doc = store.list_documents(ALICE)[0]
    assert doc["expires_at"] - doc["uploaded_at"] == 2 * 3600


def test_hybrid_retriever_and_bm25_are_scoped_to_the_workspace(store):
    from retrieval.retriever import Retriever

    store.upsert(_chunks("doc-a", "alice.pdf", ["zebra migration routes", "alpha", "beta", "gamma"]), ALICE)
    store.upsert(_chunks("doc-b", "bob.pdf", ["zebra stripes secret", "delta", "eps", "zeta"]), BOB)

    embedder = MagicMock()
    embedder.embed_query.return_value = [1.0] + [0.0] * (DIM - 1)
    with patch("retrieval.retriever.genai"):
        r = Retriever(embedder, store)

    for ws, own, other in ((ALICE, "alice.pdf", "bob.pdf"), (BOB, "bob.pdf", "alice.pdf")):
        hits = r.retrieve("zebra", workspace_id=ws, top_k=10, use_hybrid=True)
        names = {h["filename"] for h in hits}
        assert own in names and other not in names

    with pytest.raises(ValueError):
        r.retrieve("zebra", workspace_id="")


@pytest.mark.asyncio
async def test_api_requires_a_valid_workspace_header(store):
    from httpx import ASGITransport, AsyncClient

    with patch("api.main.init_db", new_callable=AsyncMock), \
         patch("api.main.DocumentParser"), patch("api.main.TextChunker"), \
         patch("api.main.GeminiEmbedder"), patch("api.main.VectorStore", return_value=store), \
         patch("api.main.Retriever"), patch("api.main.RAGGenerator"), patch("api.main.FeedbackCollector"):
        from api.main import app

        store.upsert(_chunks("doc-a", "alice.pdf", TEXTS), ALICE)
        async with app.router.lifespan_context(app):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
                assert (await c.get("/documents")).status_code == 422
                assert (await c.get("/documents", headers={"X-Workspace-Id": "short"})).status_code == 400
                mine = (await c.get("/documents", headers={"X-Workspace-Id": ALICE})).json()
                theirs = (await c.get("/documents", headers={"X-Workspace-Id": BOB})).json()
                assert [d["filename"] for d in mine["documents"]] == ["alice.pdf"]
                assert theirs["documents"] == []
                # "Clear" only clears the caller's own workspace; the global wipe needs a token.
                assert (await c.delete("/documents/all/clear", headers={"X-Workspace-Id": BOB})).status_code == 200
                assert store.count(ALICE) == 4
                assert (await c.delete("/admin/clear-all")).status_code == 403
