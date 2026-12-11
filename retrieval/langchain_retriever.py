"""
retrieval/langchain_retriever.py
─────────────────────────────────
LangChain-based RAG pipeline as an alternative to the custom pipeline.

It exists so the same retriever can be driven from LangChain's LCEL
runnables (useful when composing with other LangChain components);
retrieval quality is identical to the custom pipeline because both
share Retriever.retrieve().

The API exposes both modes:
  POST /query/sync          → custom pipeline (HyDE + Qdrant)
  POST /query/langchain     → LangChain pipeline (same hybrid retrieval, same workspace)

Usage:
    from retrieval.langchain_retriever import build_langchain_rag, run_langchain_query
    chain = build_langchain_rag(retriever=app_retriever, workspace_id="<browser session id>")
    answer = run_langchain_query(chain, "What is a primary key?")
"""

from __future__ import annotations
from typing import Any
from loguru import logger

from config import settings


def build_langchain_rag(
    retriever,
    workspace_id: str,
    top_k: int = 5,
):
    """
    Build a LangChain (LCEL) RAG chain over the user's own documents.

    Retrieval goes through DocIQ's hybrid retriever (Qdrant dense + BM25),
    wrapped as a LangChain BaseRetriever and limited to one workspace, so
    LangChain mode never sees another user's documents. Only langchain-core
    is needed, so it works on LangChain 0.3 and 1.x alike.

    Args:
        retriever    : the app's retrieval.retriever.Retriever
        workspace_id : the user's private workspace
        top_k        : number of chunks to retrieve

    Returns:
        A runnable: chain.invoke(question) -> {"question", "docs", "answer"}
    """
    try:
        from langchain_core.documents import Document
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import PromptTemplate
        from langchain_core.retrievers import BaseRetriever
        from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as e:
        raise ImportError(
            "LangChain packages missing. Run: "
            "pip install langchain-core langchain-google-genai. "
            f"Original error: {e}"
        )

    logger.info("Building LangChain RAG chain...")

    class WorkspaceRetriever(BaseRetriever):
        """LangChain adapter over DocIQ's hybrid retriever, scoped to one workspace."""

        hybrid: Any
        workspace: str
        k: int = 5

        def _get_relevant_documents(self, query: str, *, run_manager=None) -> list:
            chunks = self.hybrid.retrieve(
                question=query, workspace_id=self.workspace, top_k=self.k, use_hyde=False, rerank=False
            )
            return [
                Document(
                    page_content=str(c.get("content", "")),
                    metadata={k: v for k, v in c.items() if k not in ("content", "image_b64")},
                )
                for c in chunks
            ]

    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        temperature=0.1,
        max_retries=1,   # fail fast on quota errors instead of retrying for ~35 s
        timeout=60,
    )

    prompt = PromptTemplate.from_template(
        """You are a precise document assistant.
Answer ONLY from the provided context. Cite sources as [doc: filename, page: N].
If the context doesn't contain the answer, say so clearly.

Context:
{context}

Question: {question}

Answer:"""
    )

    def format_docs(inputs: dict) -> dict:
        separator = chr(10) * 2 + "---" + chr(10) * 2
        context = separator.join(
            f"[{d.metadata.get('filename', '?')} p.{d.metadata.get('page_number', '?')}]{chr(10)}{d.page_content}"
            for d in inputs["docs"]
        )
        return {"context": context, "question": inputs["question"]}

    chain = RunnableParallel(
        docs=WorkspaceRetriever(hybrid=retriever, workspace=workspace_id, k=top_k),
        question=RunnablePassthrough(),
    ) | RunnablePassthrough.assign(
        answer=RunnableLambda(format_docs) | prompt | llm | StrOutputParser()
    )

    logger.success("LangChain RAG chain ready")
    return chain


def run_langchain_query(chain, question: str) -> dict:
    """
    Run a question through the LangChain chain.

    Returns:
        {
          "answer": str,
          "sources": [{"filename": ..., "page": ..., "content": ...}],
          "mode": "langchain"
        }
    """
    result = chain.invoke(question)

    sources = []
    for doc in result.get("docs", []):
        sources.append({
            "filename": doc.metadata.get("filename", "unknown"),
            "page":     doc.metadata.get("page_number", "?"),
            "content":  doc.page_content[:200],
            "chunk_id": str(doc.metadata.get("chunk_id", ""))[:8],
        })

    return {
        "answer":  result["answer"],
        "sources": sources,
        "mode":    "langchain",
    }
