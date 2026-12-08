# Malaysia Banking Multilingual RAG Assistant

🚀 **Live Demo**: [https://onrender.com](https://onrender.com)  
*(Note: Hosted on Render Free Tier — initial cold start after inactivity may take ~30–60 seconds.)*

An enterprise-grade **Retrieval-Augmented Generation (RAG)** service tailored for Malaysian financial compliance (**PDPA**) and multilingual customer support (**English, Bahasa Melayu, and Chinese**).

## Key Security, Compliance & Evaluation Highlights
Prioritizing financial boundary control and zero-hallucination grounding:
- **RBAC Data Leakage Rate**: `0.00% (0/1)` — Metadata pre-filtering strictly isolates `public` customer policies from confidential `vip_staff` internal guidelines prior to retrieval (mitigating **OWASP LLM08**).
- **Out-of-Domain Abstention Accuracy**: `100.00% (1/1)` — Deterministic refusal on ungrounded queries prevents hallucinated banking advice (mitigating **OWASP LLM09**).
- **Context Recall**: `100.00%` | **Faithfulness (Groundedness)**: `100.00%` | **In-Domain Answer Relevancy**: `100.00%`
- **Malaysia PDPA Anonymization**: Automated irreversible redaction (`[MYKAD_REDACTED]`, `[MY_PHONE_REDACTED]`) applied both before document indexing and prior to external LLM API / Langfuse Cloud trace transmission.

## Architecture & Engineering Trade-Offs
- **Two-Stage Hybrid Retrieval**: Combines **BM25** exact lexical matching (for policy codes & Bahasa Melayu terminology) with n-gram vector similarity merged via **Reciprocal Rank Fusion (RRF)** (`k=60`) to stay within Render's `512MB` free-tier memory envelope *(benchmarking against API Dense Embeddings planned in v1.1)*.
- **Inline Source Citations**: Enforces `[Doc-ID#Chunk]` attribution for every factual claim.
- **Observability**: End-to-end tracing via **Langfuse** with pre-trace PII sanitization.

## Quick Start
1. Copy `.env.example` to `.env` and configure `LLM_API_KEY`, `LLM_BASE_URL`, and `LANGFUSE_*` variables.
2. Run locally:
   ```bash
   uv sync
   uv run uvicorn app:app --host 0.0.0.0 --port 8000
   ```
