"""Deterministic keyword preview of local documents without a remote model."""
import re

from ingest import RAW_DOCUMENTS, DocumentChunk, sanitize_before_indexing
from privacy import anonymize_query


class LocalPreview:
    retrieval_mode = "Offline keyword preview"

    def __init__(self):
        self.chunks = []
        for doc in RAW_DOCUMENTS:
            content = sanitize_before_indexing(doc["content"])
            parts = re.split(r"\s+(?=(?:Section|Seksyen|Bahagian) \d+|第.{1,3}[章节条])", content)
            for i, part in enumerate(parts, 1):
                self.chunks.append(DocumentChunk(
                    f"{doc['doc_id']}#S{i}", doc["doc_id"], doc["title"],
                    doc["access_level"], part,
                ))
        self.retriever = self

    async def ask(self, raw_query, user_role):
        safe = anonymize_query(raw_query)
        terms = set(re.findall(r"[a-z]{3,}|[\u4e00-\u9fff]", safe.lower()))
        terms -= {"what", "how", "for", "the", "and", "can", "are", "you", "如何", "的", "我"}
        if "冻结" in safe:
            terms.update(["freeze", "kill switch"])
        ranked = []
        for chunk in self.chunks:
            if chunk.access_level != "public" and user_role != "vip_staff":
                continue
            text = (chunk.title + " " + chunk.text).lower()
            score = sum(t in text for t in terms)
            if score:
                ranked.append((score, chunk))
        ranked.sort(key=lambda item: item[0], reverse=True)
        passages = [{"id": c.chunk_id, "title": c.title, "text": c.text}
                    for _, c in ranked[:4]]
        return {"answer": passages[0]["text"] if passages else "No matching policy found.",
                "safe_query": safe, "passages": passages, "sources": [p["id"] for p in passages],
                "degraded": False, "retrieval_mode": self.retrieval_mode}
