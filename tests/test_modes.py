"""
Query modes: safe calculator, user-safe LLM errors, non-blocking endpoints,
structured-output fallback, and the agent's document search. No Gemini key
or Qdrant needed; every model call is mocked.
"""

import asyncio
import json
import time
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from generation.errors import LLMError, RATE_LIMIT_MESSAGE, UNAVAILABLE_MESSAGE, to_llm_error

WS = {"X-Workspace-Id": "test-workspace-0001"}
CHUNKS = [{"chunk_id": "abcd1234efgh", "content": "Re-plan after 18 minutes late.",
           "page_number": 3, "filename": "h.pdf", "chunk_type": "text", "score": 0.9}]
QUOTA = Exception("429 RESOURCE_EXHAUSTED. You exceeded your current quota for project 123456")


# ── Calculator ────────────────────────────────────────────────────────────

class TestSafeCalculator:
    def calc(self, expr):
        from agents.dociq_agent import calculate
        return calculate.invoke({"expression": expr})

    @pytest.mark.parametrize("expr,expected", [
        ("15.2 * 1.18", "17.936"), ("(500 + 300) / 2", "400.0"), ("100 * (1 - 0.23)", "77.0"),
        ("2 ** 10", "1024.0"), ("-3 + 5", "2.0"), ("7 // 2", "3.0"), ("7 % 4", "3.0"), ("37 * 49", "1813.0"),
    ])
    def test_arithmetic(self, expr, expected):
        assert self.calc(expr) == expected

    @pytest.mark.parametrize("expr", ["9**9**9**9", "2 ** 100000", "10 ** 99", "1e15 ** 64", "(-8) ** 0.5"])
    def test_huge_or_complex_results_are_rejected_quickly(self, expr):
        start = time.perf_counter()
        assert self.calc(expr).startswith("Error:")
        assert time.perf_counter() - start < 0.5

    @pytest.mark.parametrize("expr", ["__import__('os').system('echo hi')", "abs(-1)", "x + 1",
                                      "().__class__", "1 if 1 else 2", "[1, 2]", "True + 1"])
    def test_non_arithmetic_is_rejected(self, expr):
        assert self.calc(expr).startswith("Error:")

    def test_division_by_zero(self):
        assert self.calc("1/0") == "Error: division by zero"

    def test_long_input_rejected(self):
        assert self.calc("1+" * 150 + "1").startswith("Error:")


# ── Error mapping ─────────────────────────────────────────────────────────

def test_error_mapping_hides_provider_details():
    err = to_llm_error(QUOTA)
    assert err.rate_limited and err.status_code == 429 and str(err) == RATE_LIMIT_MESSAGE
    assert "123456" not in str(err)
    other = to_llm_error(Exception("API key not valid for project 999"))
    assert other.status_code == 503 and str(other) == UNAVAILABLE_MESSAGE


def test_generator_raises_user_safe_error():
    from generation.generator import RAGGenerator
    gen = RAGGenerator()
    gen.model = MagicMock()
    gen.model.generate_content.side_effect = QUOTA
    with pytest.raises(LLMError) as exc:
        gen.generate("q", CHUNKS)
    assert exc.value.rate_limited


def test_stream_does_not_repeat_tokens_after_partial_failure():
    from generation.generator import RAGGenerator
    gen = RAGGenerator()

    def stream(*_, **__):
        yield MagicMock(text="Hello ")
        raise Exception("503 overloaded")

    gen.model = MagicMock()
    gen.model.generate_content.side_effect = stream
    out = list(gen.generate_stream("q", CHUNKS))
    assert out[0] == "Hello "
    assert "".join(out).count("Hello") == 1
    assert "503" not in "".join(out)


# ── Structured output ────────────────────────────────────────────────────

def _engineer(responses):
    from generation.prompt_engineer import PromptEngineer
    pe = PromptEngineer()
    pe.model = MagicMock()
    pe.model.generate_content.side_effect = [MagicMock(text=r) for r in responses]
    return pe


def test_structured_uses_json_mode_and_parses():
    body = {"answer": "18 minutes [abcd1234]", "confidence": 0.9, "citations": ["abcd1234"],
            "needs_more_context": False, "reasoning": "p.3"}
    pe = _engineer([json.dumps(body)])
    result = pe.generate_structured("q", CHUNKS)
    assert result.confidence == 0.9 and result.citations == ["abcd1234"]
    assert pe.model.generate_content.call_args.kwargs["generation_config"] == {"response_mime_type": "application/json"}


def test_structured_fallback_has_no_invented_confidence():
    pe = _engineer(["not json at all", "Plain answer [abcd1234]"])
    result = pe.generate_structured("q", CHUNKS)
    assert result.answer == "Plain answer [abcd1234]"
    assert result.confidence is None


def test_structured_rejects_out_of_range_confidence():
    pe = _engineer([json.dumps({"answer": "a", "confidence": 7}), "fallback"])
    assert pe.generate_structured("q", CHUNKS).confidence is None


# ── API: every mode fails the same way ───────────────────────────────────

@pytest.fixture
def client():
    from api.main import app
    with patch("api.main.VectorStore") as VS, patch("api.main.Retriever") as R, \
         patch("api.main.GeminiEmbedder"), patch("api.main.RAGGenerator") as G, \
         patch("api.main.PromptEngineer") as PE, patch("api.main.init_db"), \
         patch("api.main.FeedbackCollector"):
        VS.return_value.delete_expired.return_value = 0
        R.return_value.retrieve.return_value = CHUNKS
        G.return_value.generate.side_effect = to_llm_error(QUOTA)
        PE.return_value.generate_cot.side_effect = to_llm_error(QUOTA)
        PE.return_value.generate_structured.side_effect = to_llm_error(QUOTA)
        with TestClient(app) as c:
            yield c


@pytest.mark.parametrize("endpoint", ["/query/sync", "/query/cot", "/query/structured"])
def test_quota_error_is_429_with_short_message(client, endpoint):
    r = client.post(endpoint, headers=WS, json={"question": "q"})
    assert r.status_code == 429
    assert r.json()["detail"] == RATE_LIMIT_MESSAGE


def test_agent_quota_error_is_429(client):
    with patch("agents.dociq_agent.run_agent", side_effect=to_llm_error(QUOTA)):
        r = client.post("/query/agent", headers=WS, json={"question": "q"})
    assert r.status_code == 429 and r.json()["detail"] == RATE_LIMIT_MESSAGE


def test_langchain_quota_error_is_429(client):
    with patch("retrieval.langchain_retriever.run_langchain_query", side_effect=QUOTA):
        r = client.post("/query/langchain", headers=WS, json={"question": "q"})
    assert r.status_code == 429 and "123456" not in r.text


def test_agent_endpoint_passes_app_retriever(client):
    from api.main import app
    with patch("agents.dociq_agent.run_agent", return_value="ok") as run:
        r = client.post("/query/agent", headers=WS, json={"question": "q"})
    assert r.status_code == 200 and r.json()["answer"] == "ok"
    assert run.call_args.args[2] is app.state.retriever


def test_cot_does_not_block_other_requests(client):
    """A slow Gemini call in /query/cot must run in a worker thread, not on the event loop."""
    from api.main import app

    def slow(*_):
        time.sleep(1.0)
        return "reasoned answer"

    app.state.prompt_engineer.generate_cot.side_effect = slow

    async def scenario():
        import httpx
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as ac:
            cot = asyncio.create_task(ac.post("/query/cot", headers=WS, json={"question": "q"}))
            await asyncio.sleep(0.1)
            t = time.perf_counter()
            health = await ac.get("/health")
            health_s = time.perf_counter() - t
            return (await cot), health, health_s

    cot, health, health_s = asyncio.run(scenario())
    assert cot.status_code == 200 and health.status_code == 200
    assert health_s < 0.5, f"/health waited {health_s:.2f}s behind /query/cot"


# ── Agent document search ────────────────────────────────────────────────

def test_agent_search_uses_hybrid_retriever_in_workspace():
    from agents.dociq_agent import search_documents
    retriever = MagicMock()
    retriever.retrieve.return_value = CHUNKS
    out = search_documents.invoke({"query": "re-plan"},
                                  config={"configurable": {"workspace_id": "ws-a", "retriever": retriever}})
    kwargs = retriever.retrieve.call_args.kwargs
    assert kwargs["workspace_id"] == "ws-a" and kwargs["use_hybrid"] is True
    assert "[h.pdf p.3]" in out and "18 minutes" in out


def test_agent_search_without_workspace_finds_nothing():
    from agents.dociq_agent import search_documents
    retriever = MagicMock()
    out = search_documents.invoke({"query": "x"}, config={"configurable": {"retriever": retriever}})
    assert "No documents" in out and not retriever.retrieve.called


def test_agent_step_limit_returns_message():
    from langgraph.errors import GraphRecursionError

    import agents.dociq_agent as agent_mod
    with patch.object(agent_mod, "get_agent") as get:
        get.return_value.invoke.side_effect = GraphRecursionError("limit")
        assert agent_mod.run_agent("q", "ws") == agent_mod.STEP_LIMIT_MESSAGE


def test_agent_quota_error_raises_llm_error():
    import agents.dociq_agent as agent_mod
    with patch.object(agent_mod, "get_agent") as get:
        get.return_value.invoke.side_effect = QUOTA
        with pytest.raises(LLMError) as exc:
            agent_mod.run_agent("q", "ws")
    assert exc.value.rate_limited
