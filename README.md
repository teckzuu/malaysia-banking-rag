# Malaysia Banking Multilingual RAG Assistant

An enterprise-grade **Retrieval-Augmented Generation (RAG)** service tailored for Malaysian financial compliance (**PDPA**) and multilingual customer support (**English, Bahasa Melayu, and Chinese**).

## Key Architecture & Engineering Highlights
- **Two-Stage Hybrid Retrieval & Reranking**:
  - **Stage 1 (Recall)**: Combines **BM25** lexical search with multilingual dense embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) merged via **Reciprocal Rank Fusion (RRF)**.
  - **Stage 2 (Rerank)**: Refines top candidates using a **Cross-Encoder** (`ms-marco-MiniLM-L-6-v2`) for high-precision grounding.
- **Role-Based Access Control (OWASP LLM08)**: Metadata pre-filtering isolates `public` banking policies from confidential `vip_staff` internal guidelines prior to retrieval.
- **Malaysia PDPA Compliance**: Automated irreversible anonymization (`[MYKAD_REDACTED]`, `[MY_PHONE_REDACTED]`) applied both before document indexing and prior to external LLM API / Langfuse Cloud transmission.
- **Strict Grounding & Inline Citations**: Enforces `[Doc-ID#Chunk]` source attribution and deterministic abstention for out-of-domain queries.
- **Observability & Automated Evaluation**: Integrated with **Langfuse** tracing and a RAGAS-style evaluation pipeline (`eval_rag.py`).

## Automated Evaluation Report (`eval_report.json`)
Evaluated across EN/BM/ZH multilingual queries, RBAC boundary checks, and out-of-domain abstention cases:
- **Context Recall**: `100.00%`
- **Faithfulness (Groundedness)**: `100.00%`
- **Answer Relevancy**: `75.00%` *(100% on in-domain & RBAC cases; strict abstention triggered on out-of-domain query)*

## Quick Start
1. Copy `.env.example` to `.env` and fill in your `LLM_API_KEY`, `LLM_BASE_URL`, and `LANGFUSE_*` keys.
2. Install dependencies and run the FastAPI server:
   ```bash
   uv sync
   uv run uvicorn app:app --host 0.0.0.0 --port 8000
   ```
3. Open `http://localhost:8000/docs` to test `POST /ask`.
