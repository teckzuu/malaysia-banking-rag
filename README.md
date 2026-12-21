Malaysia Banking Multilingual RAG Assistant

## Run the local portfolio demo

On Windows, double-click **Start demo.cmd** with uv and Python 3.14 installed. The first launch downloads packages. The launcher tries port 8000 and switches to a free local port if needed. It opens the URL printed after startup. To prefer another port, run `$env:DEMO_PORT = "18419"` in PowerShell, then run `& '.\Start demo.cmd'` in that terminal. Set `DEMO_PORT` to `0` for automatic selection on every run. Read both generated credentials in the terminal. Stop with Ctrl+C. Each launch rotates the two demo passwords and signing secret while retaining demo.sqlite3. Keep the terminal private.

Sign in as demo-vip_staff and index a sample Markdown or text file. The file selector accepts up to 60 KB. Search Staff uploads to see local matches. Sign out and sign in again to inspect saved answers. The demo-customer account cannot use the staff library. Guest searches are not saved. Delete history removes saved questions and answers for this account.

The local policy preview uses keywords over sections of the six sample documents. The Evaluation tab displays historical metrics from eval_report.json. The original hybrid provider mode needs its full environment and may use external services. Staff uploads use a separate local keyword search in both modes. Staff can read all uploaded passages. Use synthetic text only. Masking covers selected ID and phone formats. The last 30 results per account are stored in plain text, scoped to username and role. They are not passed to the model as conversation memory.

## Retrieval and evaluation checks

The offline preview matches overlapping Chinese character pairs. Both the preview and hybrid retriever expand selected Chinese account-lock and outgoing-payment suspension terms into English search terms. The original filtered question is preserved for generation. This is a small vocabulary bridge, with no policy for unlocking a frozen account.

Run **python -m unittest -v test_interview** for listener, retrieval and retry regression checks. Use the full project environment for all cases. The lightweight preview skips checks that require missing provider or retrieval dependencies.

With the full environment and provider credentials, **python eval_rag.py** runs the live benchmark and replaces the saved evaluation report on completion. Generation and judging retry transient rate limits up to three times with exponential delays of 2, 4 and 8 seconds. Longer server hints are honored up to 60 seconds. Quota exhaustion and longer delays stop the run. Live calls can incur charges.

## Selecting local storage

The Windows launcher always uses its own demo.sqlite3. For PostgreSQL, use the manual account workflow below with a dedicated local database and set **POLICY_DB** in the server process before provisioning accounts. Restart with the same database to recover stored records. Switch back by stopping the server and using **Start demo.cmd**. No data moves between the two stores. The machine-specific PostgreSQL runtime, credentials and data directory stay outside this repository.

## Account and deployment guide

Install requirements-preview.txt in an isolated Python 3.14 environment. For the account workflow configure a random JWT_SECRET of at least 32 characters and set POLICY_DB to a writable SQLite filename or PostgreSQL URL. Provision accounts with python identity.py USER ROLE. Choose customer or vip_staff. Set POLICY_OFFLINE=1, REFUND_MODE=mcp, TOOL_TIMEOUT=40 and PYTHON_DOTENV_DISABLED=1. Start python -m uvicorn app:app --port 8000. The login endpoint issues a 30-minute JWT held in page memory. Logout clears the browser session. Tokens remain valid until expiry. Legacy API keys are disabled when JWT_SECRET is set.

For Docker Compose, inject a long random JWT_SECRET and a URL-safe DB_PASSWORD from a secret manager, then run docker compose -f compose.demo.yml up --build -d. Create accounts with docker compose -f compose.demo.yml exec web python identity.py USER ROLE. The demo image is limited to offline dependencies and the port is bound to loopback. For a managed container use Dockerfile.demo, the same port and a dedicated PostgreSQL URL with TLS. Configure HTTPS, login throttling, resource limits, backups and retention before considering public traffic. This is a portfolio demo.

Run python -m unittest discover -v with demo environment variables unset for SQLite checks. Use TEST_POSTGRES only with a new disposable database for python -m unittest test_accounts. CI defines separate database and container checks.

## Original project overview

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
