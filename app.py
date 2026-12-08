from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from rag_pipeline import BankingRAGAssistant

rag_engine: BankingRAGAssistant | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_engine
    rag_engine = BankingRAGAssistant()
    yield

app = FastAPI(
    title="Malaysia Multilingual Banking RAG Assistant",
    description="Hybrid Search (BM25 + Dense Vector + RRF) + PDPA Anonymization + RBAC",
    version="1.1.0",
    lifespan=lifespan,
)

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    user_role: str = Field("public", pattern="^(public|vip_staff)$")

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "retrieval_mode": rag_engine.retriever.retrieval_mode if rag_engine else "initializing",
        "chunks": len(rag_engine.retriever.chunks) if rag_engine else 0,
    }


@app.post("/api/ask")
async def ask_rag(req: QueryRequest):
    return await rag_engine.ask(raw_query=req.query, user_role=req.user_role)

# 内置极简前端演示页面（访问根路径 / 即可直接体验多语问答、权限切换与引用溯源！）
@app.get("/", response_class=HTMLResponse)
async def home_ui():
    return """
    <!DOCTYPE html>
    <html>
    <head><meta charset="utf-8"><title>Malaysia Banking RAG Demo</title></head>
    <body style="font-family: sans-serif; max-width: 720px; margin: 40px auto; padding: 20px;">
      <h2>🏦 Malaysia Multilingual Banking RAG Assistant</h2>
      <p>Supports <b>EN / BM / 中文</b>, Hybrid Search (BM25 + Vector + RRF), RBAC & PDPA Anonymization.</p>
      <label>Role: <select id="role"><option value="public">Public Customer</option><option value="vip_staff">VIP Relationship Manager</option></select></label><br><br>
      <textarea id="q" rows="3" style="width:100%;" placeholder="Ask about First Home Loan, Credit Card Annual Fee Waiver, or VIP TT limit..."></textarea><br><br>
      <button onclick="send()" style="padding: 10px 20px; cursor: pointer;">Ask RAG Assistant</button>
      <pre id="out" style="background:#f4f4f4; padding:15px; margin-top:20px; white-space:pre-wrap;"></pre>
      <script>
        async function send() {
          document.getElementById('out').innerText = 'Searching & Generating...';
          const res = await fetch('/api/ask', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({query: document.getElementById('q').value, user_role: document.getElementById('role').value})
          });
          const data = await res.json();
          document.getElementById('out').innerText =
            '🛡️ PDPA Sanitized Query: ' + data.safe_query + '\\n' +
            '📚 Cited Chunks: ' + JSON.stringify(data.sources) + '\\n\\n' +
            '🤖 Answer:\\n' + data.answer;
        }
      </script>
    </body>
    </html>
    """
