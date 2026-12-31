# Banking Policy Assistant

Personal AI-assisted engineering project. Local demonstration with synthetic records. The screenshot shows an actual offline browser session.

![Desktop workflow](docs/demo.png)

A support representative can check a source before relying on a response. Sign in as vip_staff to browse policies, preview text, upload a small synthetic Markdown file, ask a question and compare retrieval methods.

## Architecture

```mermaid
flowchart LR
Browser --> FastAPI --> RoleFilter --> Retrieval --> Citations
FastAPI --> Store[(Accounts and history)]
Benchmark --> Dashboard
```

## Run locally

Use Python 3.14 and uv. On Windows open **Start demo.cmd**. Alternatively run

```sh
uv run --no-project --python 3.14 --with-requirements requirements-preview.txt python demo.py
```

Use the URL printed at startup. The default is http://127.0.0.1:8000 with an available-port fallback. DEMO_PORT selects a preferred port. The terminal prints temporary credentials. Keep them private.

1. Try a suggested public question and compare its answer with the retrieved passages.
2. Sign in as demo-vip_staff. Browse the catalog, preview a source and upload a synthetic TXT or Markdown document up to 60,000 characters. Inspect a duplicate rejection and compare visibility as demo-customer.
3. Review recent questions, clear history when appropriate and open evaluation to inspect the development cases.

## Runtime and verification

FastAPI serves policy.html and the JSON API from app:app. JWT identity gates private documents and saved history. The launcher uses a local demo.sqlite3 and POLICY_OFFLINE=1. For a separately provisioned service POLICY_DB accepts a SQLite path or PostgreSQL URL. The live path initializes an OpenAI-compatible client from LLM_API_KEY, LLM_BASE_URL and LLM_MODEL. Verify provider access and document processing rules before enabling it. Do not expose a demo database or secrets publicly.

For the full regression suite install requirements.txt in a clean Python 3.14 environment, then run `python -m unittest discover -v`. The smaller preview requirements cover the offline app. Run `python bench_v2.py` with the full dependencies for the lexical comparison. The historical Render URL returned HTTP 502 during the December 31 check. Use the local demo.

## Evidence and limits

On 32 development examples, correct abstentions improved from 3/13 to 9/13 but top-four hits fell from 15/19 to 14/19. Run python bench_v2.py to regenerate development.json. The comparison uses lexical methods and does not validate live embedding quality or financial advice.

Rollback by using the preserved original checkout and original database. Keep v2 data separate. For the previous setup notes see README.md in commit 3d0f9f6.
