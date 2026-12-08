# Malaysia Banking Multilingual RAG Assistant

🚀 **Live Demo**: [https://malaysia-banking-rag.onrender.com/]
*(Note: Hosted on Render Free Tier — initial cold start after inactivity may take ~30–60 seconds.)*

An enterprise-grade **Retrieval-Augmented Generation (RAG)** service tailored for Malaysian financial compliance (**PDPA**) and multilingual customer support (**English, Bahasa Melayu, and Chinese**).

## Key Security, Compliance & Benchmark Highlights (20-Case Golden Set)
Evaluated across 20 multilingual queries (EN / BM / ZH), cross-lingual paraphrases, RBAC boundary checks, and out-of-domain abstention cases:

| Retrieval Architecture | RBAC Leakage Rate | Abstention Accuracy | Context Recall | Context Precision@1 | Faithfulness | In-Domain Relevancy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1.0 Baseline** (`BM25 + TF-IDF RRF`) | `0.00% (0/4)` | `100.00% (4/4)` | `75.00%` | `75.00%` | `85.00%` | `83.33%` |
| **v1.1 Upgraded** (`BM25 + Multilingual Dense RRF`) | **`0.00% (0/4)`** | **`100.00% (4/4)`** | **`91.67% (+16.67%)`** | **`75.00%`** | **`90.00% (+5.00%)`** | **`83.33%`** |
| **v1.2 Prod** (`Jieba BM25 + Sparse/API RRF`) | **0.00% (0/4)** | **100.00% (4/4)** | **83.33%** | **83.33%** | **95.00%** | **83.33%** |

### Engineering Trade-Offs & Security Controls
- **Why Hybrid RRF (`BM25 + ONNX Dense Embedding`)**: Lexical-only matching (`TF-IDF`) suffered a `16.67%` recall drop on cross-lingual Chinese/Malay paraphrased queries. Upgrading to quantized ONNX `paraphrase-multilingual-MiniLM-L12-v2` (`fastembed`) recovered semantic recall while staying within Render's `512MB` free-tier RAM envelope.
- **Role-Based Access Control (OWASP LLM08)**: Metadata pre-filtering strictly isolates `public` customer policies from confidential `vip_staff` guidelines prior to retrieval.
- **Malaysia PDPA Compliance**: Irreversible anonymization (`[MYKAD_REDACTED]`, `[MY_PHONE_REDACTED]`) applied both before document indexing and prior to external LLM API / Langfuse Cloud trace transmission.
- **Strict Grounding & Citations**: Enforces `[Doc-ID#Chunk]` attribution and deterministic abstention (mitigating **OWASP LLM09**).

### Production Incident: OOM at 512MB
- **Symptom**: Container crashed with `Ran out of memory (used over 512MB)` on Render Free Tier.
- **Root Cause**: Loading local ONNX multilingual embedding model (~420MB) alongside FastAPI and Python runtime exceeded the 512MB RAM limit.
- **Resolution**: Offloaded dense embedding to optional Cloud API with automatic fallback to `scipy.sparse` TF-IDF + `jieba` Chinese tokenization, reducing steady-state RAM to **<150MB** while lifting Precision@1 to 83.33% and Faithfulness to 95.00%.

## Quick Start
1. Copy `.env.example` to `.env` and fill in `LLM_API_KEY`, `LLM_BASE_URL`, and `LANGFUSE_*`.
2. Run locally:
   ```bash
   uv sync
   uv run uvicorn app:app --host 0.0.0.0 --port 8000
   ```
