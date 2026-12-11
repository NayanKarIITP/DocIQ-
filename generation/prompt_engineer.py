"""
generation/prompt_engineer.py
──────────────────────────────
Alternative answer styles over the same retrieved chunks:

  1. Chain-of-thought  — the model writes its step-by-step reasoning, then the answer
  2. Structured output — JSON validated into a Pydantic model (answer, citations,
                         needs_more_context, self-reported confidence)
  3. Few-shot          — example Q&A pairs before the real question (used as the
                         structured-output fallback)

These modes are not covered by evals/evaluate.py; only the default pipeline is.

Usage:
    from generation.prompt_engineer import PromptEngineer
    pe = PromptEngineer()
    answer = pe.generate_cot(question, chunks)
    result = pe.generate_structured(question, chunks)
"""

from __future__ import annotations
import json
import time
from typing import Optional

import google.generativeai as genai
from loguru import logger
from pydantic import BaseModel, Field, ValidationError

from config import settings
from generation.errors import LLMError, is_transient, to_llm_error


# ── Pydantic schema for structured output ─────────────────────────────────

class RAGAnswer(BaseModel):
    """Structured answer from the RAG system."""
    answer: str = Field(description="The complete answer to the question")
    confidence: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="The model's own 0-1 estimate of how well the context answers the question. "
                    "Self-reported, not calibrated. None when it could not be obtained.",
    )
    citations: list[str] = Field(default_factory=list, description="chunk_ids cited in the answer")
    needs_more_context: bool = Field(
        default=False, description="True if the documents don't fully answer the question"
    )
    reasoning: str = Field(default="", description="Brief explanation of how the answer was derived")


# ── Prompt templates ──────────────────────────────────────────────────────

COT_TEMPLATE = """You are an expert document analyst. Think step by step.

STEP 1 — UNDERSTAND the question:
What exactly is being asked? What type of answer is needed (fact, explanation, comparison)?

STEP 2 — IDENTIFY relevant context:
Which chunks contain information relevant to this question?

STEP 3 — REASON from evidence:
What does the evidence say? Are there contradictions? Is the information complete?

STEP 4 — FORMULATE answer:
State your answer clearly with inline citations [chunk_id].

STEP 5 — VERIFY:
Does the answer directly address the question? Is every claim supported?

---
CONTEXT CHUNKS:
{context}

QUESTION: {question}

Begin your step-by-step reasoning:"""


FEW_SHOT_TEMPLATE = """You are a precise document Q&A assistant.
Answer ONLY from the provided context. Always cite sources as [chunk_id].

--- EXAMPLES ---

Example 1:
Context: [a1b2c3d4] SQL Notes p.3 | A primary key uniquely identifies each record in a table.
Question: What is a primary key?
Answer: A primary key uniquely identifies each record in a table [a1b2c3d4].
Sources: [a1b2c3d4]

Example 2:
Context: [e5f6g7h8] ML Guide p.12 | Supervised learning uses labeled training data.
Question: What was the revenue in Q3?
Answer: The provided documents don't contain information about Q3 revenue.
Sources: none

--- YOUR TURN ---

Context:
{context}

Question: {question}

Answer:"""


STRUCTURED_TEMPLATE = """Analyze the question and context, then respond with a JSON object.

Context chunks:
{context}

Question: {question}

Respond with ONLY valid JSON in this exact format (no markdown, no explanation):
{{
  "answer": "your complete answer with inline [chunk_id] citations",
  "confidence": 0.85,
  "citations": ["chunk_id_1", "chunk_id_2"],
  "needs_more_context": false,
  "reasoning": "brief explanation of how you derived the answer"
}}

Rules:
- confidence: 0.9+ if context directly answers, 0.5-0.9 if partial, 0.0-0.5 if insufficient
- needs_more_context: true if the question cannot be fully answered from context
- citations: only chunk_ids that you actually used in your answer"""


# ── Prompt Engineer class ─────────────────────────────────────────────────

class PromptEngineer:
    """Chain-of-thought, structured and few-shot prompting with the app's Gemini model.
    Create once and reuse; every method is a blocking call (run it in a thread from async code)."""

    def __init__(self):
        genai.configure(api_key=settings.gemini_api_key)
        self.model = genai.GenerativeModel(f"models/{settings.gemini_model}")
        logger.info("PromptEngineer ready")

    def _call(self, prompt: str, json_mode: bool = False) -> str:
        """One Gemini call with a timeout and one retry on transient errors.
        Raises LLMError (user-safe message) on failure."""
        config = {"response_mime_type": "application/json"} if json_mode else None
        for attempt in range(2):
            try:
                response = self.model.generate_content(
                    prompt, generation_config=config, request_options={"timeout": 60}
                )
                return response.text
            except Exception as e:
                if attempt == 0 and is_transient(e):
                    logger.warning(f"Transient Gemini error ({e}); retrying in 1.5s")
                    time.sleep(1.5)
                    continue
                logger.error(f"Gemini call failed: {e}")
                raise to_llm_error(e) from e
        raise LLMError("The AI service could not answer just now. Please try again.")

    # ── 1. Chain-of-Thought ───────────────────────────────────────────────

    def generate_cot(self, question: str, chunks: list[dict]) -> str:
        """Step-by-step reasoning followed by the answer, with [chunk_id] citations."""
        return self._call(COT_TEMPLATE.format(context=self._format_context(chunks), question=question))

    # ── 2. Few-shot prompting ────────────────────────────────────────────

    def generate_few_shot(self, question: str, chunks: list[dict]) -> str:
        """Few-shot prompt with two worked examples (one answerable, one not)."""
        return self._call(FEW_SHOT_TEMPLATE.format(context=self._format_context(chunks), question=question))

    # ── 3. Structured output ─────────────────────────────────────────────

    def generate_structured(self, question: str, chunks: list[dict]) -> RAGAnswer:
        """
        Ask Gemini for JSON (response_mime_type=application/json) and validate it
        into RAGAnswer. If the JSON is unusable, fall back to a plain few-shot
        answer with confidence=None rather than inventing a number.
        Raises LLMError if Gemini itself fails.
        """
        raw = self._call(
            STRUCTURED_TEMPLATE.format(context=self._format_context(chunks), question=question),
            json_mode=True,
        ).strip()
        if raw.startswith("```"):  # defensive: some models still fence JSON
            raw = raw.strip("`")
            raw = raw[4:] if raw.lower().startswith("json") else raw

        try:
            return RAGAnswer(**json.loads(raw))
        except (json.JSONDecodeError, ValidationError, TypeError) as e:
            logger.warning(f"Structured output unusable ({e}); falling back to a plain answer")
            return RAGAnswer(
                answer=self.generate_few_shot(question, chunks),
                confidence=None,
                citations=[],
                needs_more_context=False,
                reasoning="Structured output could not be parsed, so this is a plain answer without a confidence score.",
            )

    # ── Utility ──────────────────────────────────────────────────────────

    def _format_context(self, chunks: list[dict]) -> str:
        parts = []
        for c in chunks:
            cid   = c.get("chunk_id", "unknown")[:8]
            ctype = c.get("chunk_type", "text")
            fname = c.get("filename", "")
            page  = c.get("page_number", "?")
            text  = c.get("content", "").strip()
            score = c.get("rerank_score", c.get("score", 0))
            parts.append(
                f"[{cid}] {ctype.upper()} | {fname} p.{page} "
                f"| score={score:.2f}\n{text}"
            )
        return "\n\n---\n\n".join(parts)
