"""Keep uploaded staff records local and outside the external model context."""
import hashlib
import json
import re

from fastapi import HTTPException
from identity import db
from privacy import anonymize_query


def library(run):
    run("""CREATE TABLE IF NOT EXISTS documents(
        id INTEGER PRIMARY KEY, title TEXT, body TEXT, fingerprint TEXT UNIQUE)""")


def save_document(title, body):
    body = anonymize_query(body.strip())
    if len(body) < 10 or len(body) > 60000 or "\x00" in body:
        raise HTTPException(422, "Use 10 to 60,000 characters of plain text")
    with db() as run:
        library(run)
        fingerprint = hashlib.sha256(body.encode()).hexdigest()
        if run("SELECT id FROM documents WHERE fingerprint=?", (fingerprint,)).fetchone():
            raise HTTPException(409, "Document already indexed")
        run("INSERT INTO documents(title,body,fingerprint) VALUES (?,?,?)",
            (anonymize_query(title), body, fingerprint))
    return {"status": "indexed"}


def documents():
    with db() as run:
        library(run)
        return [dict(r) for r in run("SELECT id,title FROM documents ORDER BY id DESC").fetchall()]


def search(query):
    safe = anonymize_query(query)
    words = set(re.findall(r"[a-z0-9]{3,}|[\u4e00-\u9fff]", safe.lower()))
    results = []
    with db() as run:
        library(run)
        for row in run("SELECT * FROM documents ORDER BY id DESC").fetchall():
            for start in range(0, len(row["body"]), 700):
                text = row["body"][start:start+800]
                score = sum(w in text.lower() for w in words)
                if score:
                    results.append((score, {"id": f"UPLOAD-{row['id']}#{start//700+1}",
                                            "title": row["title"], "text": text}))
    passages = [p for _, p in sorted(results, key=lambda pair: -pair[0])[:4]]
    return {"safe_query": safe, "answer": passages[0]["text"] if passages else "No matching passage.",
            "sources": [p["id"] for p in passages], "passages": passages,
            "retrieval_mode": "Staff library · local keyword search", "degraded": False}


def history(name, role, result=None, clear=False):
    with db() as run:
        run("""CREATE TABLE IF NOT EXISTS conversations(
            id INTEGER PRIMARY KEY, owner TEXT, scope TEXT, payload TEXT)""")
        if clear:
            run("DELETE FROM conversations WHERE owner=?", (name,))
            return []
        if result is not None:
            run("INSERT INTO conversations(owner,scope,payload) VALUES (?,?,?)",
                (name, role, json.dumps(result)))
            run("""DELETE FROM conversations WHERE owner=? AND id NOT IN
                (SELECT id FROM conversations WHERE owner=? ORDER BY id DESC LIMIT 30)""", (name, name))
            return
        return [json.loads(r["payload"]) for r in run(
            "SELECT payload FROM conversations WHERE owner=? AND scope=? ORDER BY id DESC LIMIT 30",
            (name, role)).fetchall()]
