"""
agents/dociq_agent.py
──────────────────────
LangGraph-powered autonomous agent for DocIQ.

Tools available:
  1. search_documents  → searches your Qdrant vector store
  2. web_search        → DuckDuckGo search for recent info
  3. calculate         → safe arithmetic evaluation

The agent decides which tools to call and in what order (ReAct pattern:
reason, act, observe, repeat) and stops when it has enough to answer.

Usage:
    from agents.dociq_agent import run_agent
    answer = run_agent("What was the revenue, and how does it compare to inflation?", workspace_id="<browser session id>")
"""

from __future__ import annotations
import ast
import math
import operator
import threading
from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.errors import GraphRecursionError
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode, tools_condition
from loguru import logger

from config import settings
from generation.errors import to_llm_error


SYSTEM_PROMPT = """You are DocIQ's research agent. The user has uploaded PDF documents.

Rules:
1. For any question that could be about the user's documents, call search_documents FIRST,
   even if you think you know the answer. Prefer what the documents say over your own knowledge.
2. Use web_search only when the documents do not contain the answer, or the user asks about
   current events or the wider world. Say clearly which parts of your answer came from the web.
3. Use calculate for any arithmetic instead of doing it in your head.
4. Cite document facts as [filename p.N]. If neither the documents nor the web answer the
   question, say so plainly instead of guessing."""

_retriever = None
_retriever_lock = threading.Lock()


def _default_retriever():
    """The API passes its own Retriever through the run config; build one only when used standalone."""
    global _retriever
    with _retriever_lock:
        if _retriever is None:
            from retrieval.embedder import GeminiEmbedder
            from retrieval.retriever import Retriever
            from retrieval.vector_store import VectorStore
            _retriever = Retriever(GeminiEmbedder(), VectorStore())
        return _retriever


# ── Tool 1: Document search ───────────────────────────────────────────────

@tool
def search_documents(query: str, config: RunnableConfig) -> str:
    """
    Search the user's uploaded PDF documents for relevant passages.
    Use this first for any question about the documents, their content,
    specific facts, numbers, codes, tables, or figures.
    """
    # Injected by run_agent (not visible to the model): only this user's documents.
    configurable = (config or {}).get("configurable", {})
    workspace_id = configurable.get("workspace_id")
    if not workspace_id:
        return "No documents are available in this session."
    try:
        retriever = configurable.get("retriever") or _default_retriever()
        # Same hybrid (dense + BM25, RRF) retrieval as the default pipeline.
        results = retriever.retrieve(question=query, workspace_id=workspace_id, top_k=4, use_hybrid=True)
    except Exception as e:
        logger.error(f"Agent document search failed: {e}")
        return "Document search is unavailable right now."

    if not results:
        return "No relevant passages found in the uploaded documents."
    return "\n\n".join(
        f"[{r.get('filename', '?')} p.{r.get('page_number', '?')}] {str(r.get('content', ''))[:1200]}"
        for r in results
    )


# ── Tool 2: Web search ────────────────────────────────────────────────────

@tool
def web_search(query: str) -> str:
    """
    Search the web for information that is not in the uploaded documents,
    such as current events or general knowledge. Do not use it for questions
    the documents can answer.
    """
    try:
        from langchain_community.tools import DuckDuckGoSearchRun
        result = DuckDuckGoSearchRun().run(query)
        return result if result else "No web results found."
    except ImportError:
        return "Web search is not installed on this server."
    except Exception as e:
        logger.warning(f"Web search failed: {e}")
        return "Web search is unavailable right now."


# ── Tool 3: Calculator ────────────────────────────────────────────────────

_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MAX_EXPR_LEN = 200
_MAX_ABS = 1e15        # every intermediate result must stay below this
_MAX_EXPONENT = 64


def safe_eval(expression: str) -> float:
    """
    Evaluate +, -, *, /, //, %, ** and parentheses on numbers by walking the AST.
    No names, calls or attributes. Exponents and every intermediate value are
    bounded, so inputs like 9**9**9**9 are rejected instead of hanging the server.
    Raises ValueError for anything not allowed.
    """
    if len(expression) > _MAX_EXPR_LEN:
        raise ValueError("expression too long")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError:
        raise ValueError("not a valid arithmetic expression")

    def ev(node: Any):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            value = _UNARY_OPS[type(node.op)](ev(node.operand))
        elif isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
                raise ValueError(f"exponent larger than {_MAX_EXPONENT}")
            try:
                value = _BIN_OPS[type(node.op)](left, right)
            except OverflowError:
                raise ValueError("number too large")
        else:
            raise ValueError("only numbers and + - * / // % ** ( ) are allowed")
        if isinstance(value, complex) or (isinstance(value, float) and not math.isfinite(value)):
            raise ValueError("result is not a finite real number")
        if abs(value) > _MAX_ABS:
            raise ValueError("number too large")
        return value

    return ev(tree)


@tool
def calculate(expression: str) -> str:
    """
    Evaluate an arithmetic expression: numbers with + - * / // % ** and parentheses.
    Use this for any arithmetic, percentages or ratios.

    Examples:
        "15.2 * 1.18"         -> 17.936
        "(500 + 300) / 2"     -> 400.0
        "100 * (1 - 0.23)"    -> 77.0
    """
    try:
        return str(round(float(safe_eval(expression)), 6))
    except ZeroDivisionError:
        return "Error: division by zero"
    except ValueError as e:
        return f"Error: {e}"


# ── Agent state ───────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]


# ── Build the LangGraph agent ─────────────────────────────────────────────

def build_agent():
    """
    Build the LangGraph ReAct agent.

    Graph structure:
        [START] → agent → (tool_call?) → tools → agent → ... → END

    The agent node calls the LLM. If the LLM decides to use a tool,
    the tools node executes it and returns the result to the agent.
    This loops until the LLM produces a final answer (no tool call).
    """
    tools = [search_documents, web_search, calculate]

    # LLM with tools bound — enables tool calling
    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        temperature=0.1,
        max_retries=1,   # a quota error won't clear by retrying; fail fast instead of hanging ~35 s
        timeout=60,
    ).bind_tools(tools)

    # Agent node: calls LLM, may produce tool calls
    def call_agent(state: AgentState) -> dict:
        logger.debug(f"Agent turn — {len(state['messages'])} messages in history")
        response = llm.invoke(state["messages"])
        return {"messages": [response]}

    # Build the graph
    graph = StateGraph(AgentState)
    graph.add_node("agent", call_agent)
    graph.add_node("tools", ToolNode(tools))
    graph.set_entry_point("agent")

    # Conditional edge: if LLM called a tool → go to tools, else END
    graph.add_conditional_edges(
        "agent",
        tools_condition,
        {"tools": "tools", END: END},
    )
    # After tools always go back to agent
    graph.add_edge("tools", "agent")

    return graph.compile()


# ── Public interface ──────────────────────────────────────────────────────

# Build agent once at import time
_agent = None

def get_agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent


def _normalize_content_to_str(content) -> str:
    """Safely convert any LangChain message content (str, list of dicts, or dict) to pure string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif hasattr(item, "text"):
                parts.append(str(item.text))
            elif isinstance(item, str):
                parts.append(item)
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(content, dict):
        return str(content.get("text", content.get("answer", str(content))))
    return str(content) if content is not None else ""


STEP_LIMIT_MESSAGE = (
    "I couldn't finish answering within the step limit. "
    "Try a more specific question, or use Custom RAG mode for questions about your documents."
)


def run_agent(question: str, workspace_id: str, retriever=None, max_steps: int = 10) -> str:
    """
    Run a question through the agent and return its final answer.

    Args:
        question     : user's natural language question
        workspace_id : the user's private workspace (document search is limited to it)
        retriever    : the app's Retriever, so the agent shares its hybrid search and BM25 cache
        max_steps    : LangGraph recursion limit (agent + tool turns)

    Raises:
        LLMError if Gemini fails (user-safe message, status 429/503).
    """
    logger.info(f"Agent query: {question[:80]}...")
    try:
        result = get_agent().invoke(
            {"messages": [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=question)]},
            config={
                "recursion_limit": max_steps,
                "configurable": {"workspace_id": workspace_id, "retriever": retriever},
            },
        )
    except GraphRecursionError:
        logger.warning("Agent hit the step limit")
        return STEP_LIMIT_MESSAGE
    except Exception as e:
        logger.error(f"Agent failed: {e}")
        raise to_llm_error(e) from e

    final = result["messages"][-1]
    answer = _normalize_content_to_str(final.content if hasattr(final, "content") else str(final))
    logger.success(f"Agent completed in {len(result['messages'])} messages")
    return answer
