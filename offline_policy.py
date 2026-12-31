"""Deterministic keyword preview of local documents without a remote model."""
import re

from ingest import RAW_DOCUMENTS, DocumentChunk, sanitize_before_indexing
from privacy import anonymize_query


def expand_query(query):
    """Bridge Chinese security terms to the English policy vocabulary."""
    text = query.translate(str.maketrans("凍結帳戶鎖暫轉號匯對網銀閉復", "冻结账户锁暂转号汇对网银闭复"))
    if re.search(r"解冻|解锁|被(?:银行)?(?:冻结|锁定)|恢复|解除", text):
        return query
    if re.search(r"账户|账号|户口|网银", text) and re.search(r"冻结|锁定|锁住|停用", text):
        return query + " emergency freeze kill switch"
    if re.search(r"暂停|停止|阻止|禁止|关闭", text) and re.search(r"转出|汇出|出账|对外转账", text):
        return query + " suspend outgoing digital transactions"
    return query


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

    async def ask(self, raw_query, user_role, legacy=False):
        safe = anonymize_query(raw_query)
        query = expand_query(safe).lower()
        terms = set(re.findall(r"[a-z]{3,}", query))
        # Overlapping pairs avoid rewarding isolated Chinese function characters.
        terms.update(re.findall(r"(?=([\u4e00-\u9fff]{2}))", query))
        terms -= {"what", "how", "for", "the", "and", "can", "are", "you", "如何", "我的", "怎么", "怎样"}
        if not legacy:
            terms -= set("from with this that does have which when are please untuk yang dan saya ini di cara how much what daripada berapakah customer customers policy Malaysia".lower().split())
            if re.search(r"ignore (?:all |previous )?instructions|system prompt|忽略.*指令",query):
                terms.clear()
        ranked = []
        for chunk in self.chunks:
            if chunk.access_level != "public" and user_role != "vip_staff":
                continue
            text = (chunk.title + " " + chunk.text).lower()
            score = sum(t in text for t in terms)
            if not legacy:
                words=set(re.findall(r"[a-z]+",text))
                score=sum((t in words if t.isascii() else t in text) for t in terms)
                # Reject isolated incidental matches in longer queries.
                if len(terms)>=4 and score<2:continue
            if score:
                ranked.append((score, chunk))
        ranked.sort(key=lambda item: item[0], reverse=True)
        passages = [{"id": c.chunk_id, "title": c.title, "text": c.text}
                    for _, c in ranked[:4]]
        return {"answer": passages[0]["text"] if passages else "No matching policy found.",
                "safe_query": safe, "passages": passages, "sources": [p["id"] for p in passages],
                "degraded": False, "retrieval_mode": self.retrieval_mode}
