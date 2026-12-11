# ◈ DocIQ — Production Multimodal Agentic RAG System

> **Document question-answering over PDFs, built on Gemini, Qdrant Cloud and LangGraph.**  
> Hybrid retrieval (dense vectors + BM25 fused with Reciprocal Rank Fusion), a tool-calling agent, adaptive flowcharts, private self-expiring workspaces, and an offline evaluation harness whose numbers are in this README.

[![GitHub Repo](https://img.shields.io/badge/GitHub-DocIQ--Multimodal--RAG-181717?logo=github)](https://github.com/NayanKarIITP/DocIQ-)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit)](https://dociq-multimodal-rag.streamlit.app)
[![API Status](https://img.shields.io/badge/API-Render%20Cloud-46E3B7?logo=render)](https://dociq-api.onrender.com/health)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-3776AB?logo=python)](https://python.org)
[![License: All rights reserved](https://img.shields.io/badge/License-All%20rights%20reserved-lightgrey.svg)](LICENSE)

---

## 🌐 Live Deployments

- **Frontend Application:** [https://dociq-multimodal-rag.streamlit.app](https://dociq-multimodal-rag.streamlit.app)
- **Backend API Docs (Swagger):** [https://dociq-api.onrender.com/docs](https://dociq-api.onrender.com/docs)
- **Vector Database:** Qdrant Cloud (Managed Cluster)

---

## ⚡ Key Highlights & Core Capabilities

- **Multimodal Document Parsing:** Ingests complex PDFs containing text, native vector tables, and figures using PyMuPDF and Gemini Vision captions.
- **Hybrid Search Engine (Dense + BM25 RRF):** Fuses high-dimensional semantic vectors (Gemini Embeddings) with lexical keyword matching (BM25) using **Reciprocal Rank Fusion (RRF)**.
- **Advanced Query Expansions & Reranking:** HyDE (Hypothetical Document Embeddings) query expansion and Gemini cross-encoder reranking.
- **Autonomous Multi-Tool Agent (LangGraph):** ReAct (Reason + Act) loop dynamically selecting between Qdrant vector retrieval, live web search (DuckDuckGo), and arithmetic calculations.
- **Adaptive Visual Explanations:** Automatically generates interactive Mermaid architecture and process flowcharts when conceptual or technical depth is required.
- **Instant Document Intelligence:** One-click generation of 3-bullet Executive Summaries, Key Concepts Cheat Sheets, and Practice/Interview Quizzes with interactive answer reveals.
- **Interactive Citation & Page Visualizer:** Inspect exact source citations with relevance scores, page context drawers, and excerpt deep-dives.
- **Feedback Capture:** Every answer has 👍/👎 and a correction box; ratings and corrections are stored in SQLite as (question, preferred answer, rejected answer) pairs. An offline DPO training script exists but has not been run on real data yet (see below).
- **Private, Self-Cleaning Workspaces:** Each browser session gets its own random workspace ID. Every chunk is stored with that ID and its upload time, and every read (dense search, BM25, page view, insights, agent tool, LangChain) is filtered on both, so visitors never see each other's documents. Uploads disappear after 2 hours (`DOC_TTL_HOURS`) and a background job deletes them from Qdrant to keep storage bounded.
- **Production-Ready Backend:** Built on asynchronous FastAPI with Server-Sent Events (SSE) token streaming, Docker containerization, and memory-safe operation under 512MB RAM constraints.

---

## 🏗️ Architecture & Dataflow

```
                       ┌──────────────────────────────────────────────┐
                       │          User Uploads Multimodal PDF         │
                       └──────────────────────┬───────────────────────┘
                                              │
                    ┌─────────────────────────▼─────────────────────────┐
                    │               INGESTION LAYER                     │
                    │  PyMuPDF (Text & Vector Tables) · Gemini Vision   │
                    │  Image resizing (<800px) & base64 JPEG encoding   │
                    └─────────────────────────┬─────────────────────────┘
                                              │
             ┌────────────────────────────────┼────────────────────────────────┐
             │                                │                                │
             ▼                                ▼                                ▼
  ┌──────────────────────┐        ┌──────────────────────┐        ┌─────────────────────────┐
  │   EMBEDDING LAYER    │        │     BM25 INDEX       │        │      VECTOR STORE       │
  │ gemini-embedding-001 │        │ In-Memory Keyword    │        │ Qdrant Cloud (HNSW)     │
  │ 768-dim embeddings   │        │ Inverted Index       │        │ Cosine Metric Distance  │
  └──────────┬───────────┘        └──────────┬───────────┘        └────────────┬────────────┘
             │                               │                                 │
             └───────────────────────┬───────┴─────────────────────────────────┘
                                     │
                    ┌────────────────▼──────────────────────────────────┐
                    │            HYBRID RETRIEVAL & FUSION              │
                    │  1. HyDE Query Expansion (Hypothetical context)   │
                    │  2. Dense Vector Top-K + BM25 Lexical Top-K       │
                    │  3. Reciprocal Rank Fusion (RRF) Ranking          │
                    │  4. Gemini Cross-Encoder Candidate Reranking      │
                    └────────────────┬──────────────────────────────────┘
                                     │
                    ┌────────────────▼──────────────────────────────────┐
                    │               ORCHESTRATION PIPELINES             │
                    │  • Custom RAG (Fast token streaming via SSE)      │
                    │  • LangChain RAG (LCEL standard conversational)   │
                    │  • LangGraph Agent (Vector Search + Web + Math)   │
                    │  • Chain-of-Thought (Scratchpad step reasoning)   │
                    │  • Structured Output (Pydantic schema + score)    │
                    └────────────────┬──────────────────────────────────┘
                                     │
                    ┌────────────────▼──────────────────────────────────┐
                    │              GENERATION & INTERACTION             │
                    │  • Gemini 3.5 Flash Streaming Generation          │
                    │  • Adaptive Mermaid Flowchart Generator           │
                    │  • Page Inspector & Citation Deep-Dive Drawer     │
                    │  • One-Click Study Guide & Notes Export (.md)     │
                    └────────────────┬──────────────────────────────────┘
                                     │
                    ┌────────────────▼──────────────────────────────────┐
                    │              FEEDBACK & EVALUATION                │
                    │  • SQLite preference pairs (👍/👎 + corrections)   │
                    │  • Offline eval harness: evals/evaluate.py        │
                    │  • Optional W&B logging of query/ingest metrics   │
                    └───────────────────────────────────────────────────┘
```

---

## 📊 Evaluation (measured, reproducible)

`evals/evaluate.py` builds a fixed 16-page test PDF (`evals/corpus.py`: a fictional company handbook with two ruled tables and eight distractor pages), indexes it into a throwaway Qdrant collection, and asks 40 questions with known answer pages: 20 facts, 7 exact identifiers (error codes, config keys), 7 table lookups, 2 multi-part, and 4 questions the document cannot answer.

- **hit@4 / MRR:** is a chunk from the right page in the 4 chunks sent to the model, and how high is it ranked.
- **Correct:** Gemini judges the answer against a reference answer (numbers, names and codes must match).
- **Abstain:** on the 4 unanswerable questions, did it say so instead of inventing an answer.
- **Latency:** retrieval + generation per question, excluding time spent waiting out free-tier rate limits.

Run on 2026-12-11 with `gemini-embedding-001` and `gemini-3.5-flash-lite` ([evals/results/latest.json](evals/results/latest.json)):

| Config | hit@4 | MRR | Correct (36) | Abstain (4) | p50 | p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense only | 1.00 | 0.92 | 0.94 | 1.00 | 1.4 s | 4.0 s |
| **Hybrid (dense + BM25, RRF)** — default | 1.00 | 0.95 | **0.97** | 1.00 | 1.7 s | 4.7 s |
| Hybrid + Gemini rerank | 1.00 | 0.97 | 0.97 | 1.00 | 2.1 s | 5.2 s |

**What this shows.** Hybrid search ranks the right page higher than dense alone (MRR 0.92 → 0.95) and fixed a question where the answer page was ranked 4th by dense search and the model missed it. Reranking pushes ranking a little further (0.97) but did not improve answers here and adds about 0.4 s per query, so it stays off by default. The one answer every config got wrong ("Does Kestrel offer an iOS driver app?") is a reasoning miss, not a retrieval miss: the page saying the apps are Android-only was retrieved, but the model answered "not mentioned" instead of inferring "no".

**Limits, stated plainly.** The corpus is small (35 chunks), so retrieval is easy and hit@4 saturates at 1.00; the differences between configs are a few questions, not a statistically strong result. The same model family answers and judges. HyDE, chain-of-thought, structured output, the LangChain mode and the agent are not covered by this eval. A larger, messier corpus and a second judge are the next steps.

```bash
GEMINI_API_KEY=... QDRANT_URL=http://localhost:6333 python -m evals.evaluate          # all configs, ~30 min on the free tier
python -m evals.evaluate --configs hybrid --limit 5                                    # quick smoke test
```

---

## 🧭 Query Pipelines: When to Use What

The default (1) is the one that is measured. Modes 2–5 are alternative ways to drive the same retriever and are not yet evaluated.

| Pipeline | How It Works | Ideal Use Case |
| :--- | :--- | :--- |
| **1. Custom RAG** *(Default)* | BM25 + Qdrant Dense RRF with real-time SSE token streaming and adaptive Mermaid flowcharts. Rerank is off by default (see Evaluation). | General Q&A, definitions, summaries, and code syntax directly from PDFs. This is the only mode covered by the evaluation above. |
| **2. LangChain RAG** | The same hybrid retriever wrapped in an LCEL chain (prompt → Gemini → parser). | Composing DocIQ retrieval with other LangChain components. |
| **3. Agent (LangGraph)** | Autonomous ReAct agent with 3 tools: `search_documents`, `web_search` (DuckDuckGo), and `calculate`. | Queries requiring outside web knowledge, current 2026 data, or math calculations. |
| **4. Chain-of-Thought** | Forces step-by-step reasoning scratchpad before concluding. | Complex technical comparisons, system architecture trade-offs, and multi-step deduction. |
| **5. Structured Output** | Pydantic typed schema with an explicit confidence score (0–100%) and context sufficiency check. | Audits, exams, and high-reliability verification tasks. |

---

## 🗂️ Project Directory Structure

```
multimodal-rag/
├── api/
│   └── main.py              # Asynchronous FastAPI endpoints & SSE streaming
├── agents/
│   └── dociq_agent.py       # LangGraph autonomous ReAct agent & tools
├── ingestion/
│   ├── parser.py            # Multimodal PDF parser (PyMuPDF, tables, vision images)
│   └── chunker.py           # Sentence-aware semantic sliding window chunker
├── retrieval/
│   ├── embedder.py          # Gemini embedding engine & vision descriptor
│   ├── vector_store.py      # Qdrant client, HNSW vector search, payload filtering
│   └── retriever.py         # BM25 + Dense RRF fusion, HyDE, and reranking
├── generation/
│   ├── generator.py         # Gemini 3.5 generator, citation forcing, adaptive diagrams
│   └── prompt_engineer.py   # Chain-of-thought and structured Pydantic schemas
├── feedback/
│   ├── collector.py         # SQLite preference pairs (👍/👎 + corrections)
│   └── dpo_trainer.py       # Offline LoRA + DPO script (needs a GPU; not yet run on real data)
├── tracking/
│   └── wandb_tracker.py     # Optional Weights & Biases logging
├── ui/
│   ├── app.py               # Streamlit application with modern dark UI
│   └── templates.py         # SVG Mermaid containers, citation cards, glassmorphic CSS
├── evals/
│   ├── corpus.py            # Fixed 16-page test PDF + 40 questions with answer pages
│   ├── evaluate.py          # Retrieval + answer evaluation (hit@k, MRR, judged correctness)
│   └── results/latest.json  # Output of the last full run (quoted in this README)
├── tests/                   # pytest: unit tests + workspace isolation against a real Qdrant
├── .github/workflows/       # CI (lint, tests, Docker build) and keep-alive pings
├── config.py                # Pydantic Settings & environment variables
├── infra/Dockerfile.api     # API container (Render builds from this)
├── requirements.txt         # Runtime dependencies
└── requirements-train.txt   # Extra packages for the offline DPO script only
```

---

## 🔌 API Reference

All document and query endpoints require an `X-Workspace-Id` header (16–64 letters, digits, `-`, `_`). The Streamlit UI sends a random one per browser session; documents are only visible inside the workspace that uploaded them and expire after `DOC_TTL_HOURS` (default 2).

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/ingest` | Uploads and indexes a PDF into typed chunks (text, tables, figures). |
| `POST` | `/query` | Real-time Server-Sent Events (SSE) streaming query response. |
| `POST` | `/query/sync` | Custom Hybrid RAG synchronous query. |
| `POST` | `/query/agent` | LangGraph autonomous multi-tool agent query. |
| `POST` | `/query/cot` | Chain-of-thought step-by-step reasoning query. |
| `POST` | `/query/structured` | Returns Pydantic typed response with confidence score (0–100%). |
| `GET` | `/documents` | Lists the caller's documents, with when each one expires. |
| `GET` | `/documents/{doc_id}/insights` | Generates Executive Summary, Cheat Sheet, and Practice Quiz. |
| `GET` | `/documents/{doc_id}/page/{page}` | Retrieves all extracted multimodal blocks for a specific page. |
| `DELETE` | `/documents/{doc_id}` | Removes one of the caller's documents and its embeddings. |
| `DELETE` | `/documents/all/clear` | Removes all of the caller's documents. |
| `POST` | `/feedback` | Stores upvote/downvote and optional correction as a preference pair. |
| `GET` | `/health` | Live system health, vector count, and active model telemetry. |

---

## 🚀 Local Setup & Quickstart

### 1. Clone the repository
```bash
git clone https://github.com/NayanKarIITP/DocIQ-.git
cd DocIQ-
```

### 2. Configure Environment Variables
Create a `.env` file in the root directory:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
EMBED_MODEL=gemini-embedding-001

# Qdrant Vector DB (Cloud or Local)
QDRANT_URL=https://your-cluster-url.qdrant.io:6333
QDRANT_API_KEY=your_qdrant_api_key_here
QDRANT_COLLECTION=multimodal_rag

# Application Config
APP_ENV=production
MAX_UPLOAD_SIZE_MB=50
DOC_TTL_HOURS=2          # uploads are deleted this long after upload
# ADMIN_TOKEN=...        # optional: enables DELETE /admin/clear-all (X-Admin-Token header)
```

### 3. Install Dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 4. Run the Application
**Terminal 1 — FastAPI Backend:**
```bash
uvicorn api.main:app --reload --port 8000
```

**Terminal 2 — Streamlit Frontend:**
```bash
streamlit run ui/app.py
```

Open **http://localhost:8501** in your browser.

---

## 🐳 Docker Deployment

Run the complete stack with Docker:
```bash
docker build -t dociq-api .
docker run -p 8000:8000 --env-file .env dociq-api
```

---

## 🎯 Feedback Data and the DPO Script

Thumbs up/down and corrections are stored in SQLite as (question, chosen answer, rejected answer) pairs by `feedback/collector.py`. `feedback/dpo_trainer.py` is an offline script that would fine-tune a LoRA adapter on Llama-3-8B with Direct Preference Optimization from those pairs.

To be clear about its status: the script has **not** been run on real data. It needs a 16 GB+ GPU and a few hundred pairs, and the live deployment answers with Gemini, so a fine-tuned local model is not wired into the API. The pairs are collected today; the training step is future work.

```bash
pip install -r requirements-train.txt
python -m feedback.dpo_trainer --min-pairs 200 --epochs 2
```

---

## 📄 License

Copyright (c) 2026 Nayan Kar. **All rights reserved.** This code is public so it can be reviewed, for example by recruiters and interviewers. You may view it and run it locally to evaluate it, but you may not copy, modify, reuse, or submit any part of it as your own work without written permission. See [LICENSE](LICENSE).
