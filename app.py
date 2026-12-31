from contextlib import asynccontextmanager
from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import json
import identity
import library
from typing import Literal
import os
import secrets
from pathlib import Path

ROOT = Path(__file__).parent

rag_engine = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_engine
    if os.getenv("POLICY_OFFLINE") == "1":
        from offline_policy import LocalPreview
        rag_engine = LocalPreview()
    else:
        from rag_pipeline import BankingRAGAssistant
        rag_engine = BankingRAGAssistant()
    yield

app = FastAPI(
    title="Malaysia Multilingual Banking RAG Assistant",
    description="Hybrid Search (BM25 + Dense Vector + RRF) + PDPA Anonymization + RBAC",
    version="1.1.0",
    lifespan=lifespan,
)

app.post("/api/login")(identity.login)


def staff(authorization):
    name, role = identity.user(authorization)
    if role != "vip_staff":
        raise HTTPException(403, "Staff only")
    return name


class Upload(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    body: str = Field(max_length=60000)


@app.post("/api/documents")
def upload(doc: Upload, authorization: str = Header("")):
    staff(authorization)
    return library.save_document(doc.title, doc.body)


@app.get("/api/documents")
def list_documents(authorization: str = Header("")):
    staff(authorization)
    return library.documents()


@app.get("/api/catalog")
def catalog(authorization: str = Header("")):
    role=identity.user(authorization)[1] if authorization else "public"
    from offline_policy import LocalPreview
    return [{"id":c.chunk_id,"title":c.title,"text":c.text} for c in LocalPreview().chunks
            if c.access_level=="public" or role=="vip_staff"]

@app.get("/api/documents/{doc_id}")
def preview(doc_id:int,authorization:str=Header("")):
    staff(authorization)
    with identity.db() as run:
        library.library(run)
        row=run("SELECT title,body FROM documents WHERE id=?", (doc_id,)).fetchone()
        if not row:raise HTTPException(404,"Unknown document")
        return dict(row)

@app.get("/api/history")
def history(authorization: str = Header("")):
    return library.history(*identity.user(authorization))


@app.delete("/api/history")
def forget(authorization: str = Header("")):
    return library.history(*identity.user(authorization), clear=True)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000, pattern=r"\S")
    collection: Literal["policies", "staff"] = "policies"
    user_role: str = Field("public", pattern="^(public|vip_staff)$")

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "retrieval_mode": rag_engine.retriever.retrieval_mode if rag_engine else "initializing",
        "chunks": len(rag_engine.retriever.chunks) if rag_engine else 0,
    }


@app.post("/api/ask")
async def ask_rag(req: QueryRequest, response: Response, authorization: str = Header("")):
    response.headers["Cache-Control"] = "no-store"
    role = "public"
    name = None
    if authorization and os.getenv("JWT_SECRET"):
        name, role = identity.user(authorization)
    elif authorization:
        expected = os.getenv("STAFF_ACCESS_KEY", "")
        if not expected or not secrets.compare_digest(
            authorization.encode(), ("Bearer " + expected).encode()
        ):
            raise HTTPException(403, "Invalid staff key")
        role = "vip_staff"
    if req.user_role == "vip_staff" and role != "vip_staff":
        raise HTTPException(403, "Staff credentials required")
    if req.collection == "staff":
        staff(authorization)
        result = library.search(req.query)
    else:
        result = await rag_engine.ask(raw_query=req.query, user_role=role)
    if name:
        library.history(name, role, result)
    return result


@app.get("/api/evaluation")
def evaluation():
    report = json.loads((ROOT / "eval_report.json").read_text(encoding="utf-8"))
    allowed = ("retriever", "total_cases", "rbac_leakage_rate", "abstention_accuracy",
               "context_recall", "context_precision_at_1", "faithfulness",
               "in_domain_answer_relevancy")
    return {name: report[name] for name in allowed if name in report}


@app.get("/")
def home_ui():
    return FileResponse(ROOT / "policy.html")

@app.get('/api/development')
def development():
    return json.loads((ROOT/'development.json').read_text(encoding='utf8'))
