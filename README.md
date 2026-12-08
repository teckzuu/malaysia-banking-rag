
Malaysia Banking Multilingual RAG Assistant

🚀 Live Demo: https://malaysia-banking-rag.onrender.com/
(Note: Hosted on Render Free Tier — initial cold start after inactivity may take ~30–60 seconds. Check GET /health to inspect active retrieval mode and chunk count.)
An enterprise-grade Retrieval-Augmented Generation (RAG) service tailored for Malaysian financial compliance (PDPA) and multilingual customer support (English, Bahasa Melayu, and Chinese).

Key Security, Compliance & Benchmark Highlights (20-Case Golden Set)

Evaluated across 20 multilingual queries (EN / BM / ZH), cross-lingual paraphrases, RBAC boundary checks, and out-of-domain abstention cases:

Retrieval Architecture	Corpus Size	RBAC Leakage Rate	Abstention Accuracy	Context Recall	Context Precision@1	Faithfulness	In-Domain Relevancy
v1.0 Baseline (BM25 + TF-IDF RRF)	6 chunks	0.00% (0/4)	100.00% (4/4)	75.00%	75.00%	85.00%	83.33%
v1.1 Offline (BM25 + Local ONNX RRF)	6 chunks	0.00% (0/4)	100.00% (4/4)	91.67%	75.00%	90.00%	83.33%
v1.2 Prod (Jieba BM25 + Jina API Embedding RRF, top_k=4)	54 chunks	0.00% (0/4)	100.00% (4/4)	100.00%	66.67%	70.00%	75.00%

Scaling Observation: Expanding the knowledge base 9x (from 6 toy chunks to 54 semantic chunks across 6 Malaysian banking policies) eliminated small-sample luck and achieved 100.00% Context Recall via Jieba BM25 + jina-embeddings-v3 RRF fusion (top_k=4), while revealing realistic Precision@1 / Faithfulness trade-offs under finer chunk granularity (chunk_size=135).

Engineering Trade-Offs & Security Controls

• Environment-Aware Dual-Mode Hybrid RRF (Jieba BM25 + Cloud Embedding API): Combines jieba-tokenized Chinese + whitespace EN/BM lexical retrieval with jina-embeddings-v3 semantic vectors (RRF k=60), backed by disk vector caching (embeddings_cache.npy) and automatic runtime degradation to scipy.sparse TF-IDF / pure BM25 on API timeout.
• Role-Based Access Control (OWASP LLM08): Metadata pre-filtering strictly isolates public customer policies from confidential vip_staff guidelines prior to retrieval.
• Malaysia PDPA Compliance: Irreversible anonymization ([MYKAD_REDACTED], [MY_PHONE_REDACTED]) applied both before document indexing and prior to external Embedding/LLM API and Langfuse Cloud trace transmission.
• Strict Grounding & Citations: Enforces [Doc-ID#Chunk] attribution and deterministic abstention (mitigating OWASP LLM09).

Production Incident: OOM at 512MB & Corpus Scaling

• Symptom: Container crashed with Ran out of memory (used over 512MB) on Render Free Tier when deploying v1.1.
• Root Cause: Loading local ONNX multilingual embedding model (~420MB) alongside FastAPI and Python runtime exceeded the 512MB container RAM ceiling.
• Resolution: Offloaded dense vector inference to Cloud Embedding API (jina-embeddings-v3) with disk caching and runtime sparse fallback, cutting steady-state RAM from >512MB down to <150MB, scaling the corpus to 54 chunks, and exposing live status on GET /health.

Quick Start
1. Copy .env.example to .env and fill in LLM_API_KEY, LLM_BASE_URL, EMBEDDING_API_KEY, EMBEDDING_BASE_URL, EMBEDDING_MODEL, and LANGFUSE_*.
2. Run locally:bash
uv sync
uv run uvicorn app:app --host 0.0.0.0 --port 8000