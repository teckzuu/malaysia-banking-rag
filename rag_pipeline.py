import asyncio
import os
from privacy import anonymize_query
from dotenv import load_dotenv
from langfuse import get_client, observe
from openai import AsyncOpenAI

from ingest import RAW_DOCUMENTS, chunk_documents
from retriever import HybridRetriever

load_dotenv()

client = AsyncOpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    default_headers={"Accept-Encoding": "identity", "User-Agent": "Mozilla/5.0"},
)
MODEL_NAME = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")

RAG_SYSTEM_PROMPT = """
<role>
你是马来西亚数字银行的智能合规知识库助手。
</role>

<constraints>
1. 只能严格依据 <retrieved_context> 标签内提供的银行政策片段回答问题，绝对禁止使用外部常识脑补。
2. 每一个事实结论的句末，必须用方括号标明对应的切片编号（例如：[POL-HL-001#C1]）。
3. 如果 <retrieved_context> 中没有足够信息回答用户问题，必须严格回复：“抱歉，根据当前银行政策知识库，暂未找到相关规定，请咨询人工客服。”（切勿编造）。
4. 使用与用户提问相同的语言（中文、英文或马来文）简洁作答。
</constraints>
"""

class BankingRAGAssistant:
    def __init__(self, *, llm_client=None):
        self.llm_client = llm_client if llm_client is not None else client
        chunks = chunk_documents(RAW_DOCUMENTS)
        self.retriever = HybridRetriever(chunks)

    @observe(name="hybrid-retrieval")
    def _retrieve_step(self, safe_query: str, user_role: str):
        return self.retriever.search(safe_query, user_role=user_role, top_k=4)

    @observe(name="banking-rag-query")
    async def _run_safe_rag(self, safe_query: str, user_role: str) -> dict:
        hits, degraded = self._retrieve_step(safe_query, user_role)

        context_blocks = [
            f"[{chunk.chunk_id}] (Title: {chunk.title}): {chunk.text}"
            for chunk, _score in hits
        ]
        context_str = "\n".join(context_blocks) if context_blocks else "无可用参考资料"

        user_message = f"<retrieved_context>\n{context_str}\n</retrieved_context>\n\n用户问题：{safe_query}"
        resp = await self.llm_client.chat.completions.create(
            model=MODEL_NAME,
            temperature=0.0,
            messages=[
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )
        answer = resp.choices[0].message.content.strip()

        return {
            "safe_query": safe_query,
            "retrieval_mode": self.retriever.retrieval_mode,
            "degraded": degraded,
            "sources": [c.chunk_id for c, _ in hits],
            "passages": [
                {"id": c.chunk_id, "title": c.title, "text": c.text}
                for c, _ in hits
            ],
            "answer": answer,
        }

    async def ask(self, raw_query: str, user_role: str = "public") -> dict:
        safe_query = anonymize_query(raw_query)
        return await self._run_safe_rag(safe_query, user_role)


async def main():
    rag = BankingRAGAssistant()

    test_cases = [
        ("public", "我的身份证是 980512-04-5521，请问申请首套房贷款（First Home Loan）需要满足什么年龄和收入条件？"),
        ("public", "如何免除白金信用卡的年费？"),
        ("public", "普通客户单日跨境电汇免审核额度是多少？"),
        ("public", "马六甲鸡场街哪家鸡饭粒最好吃？"),
    ]

    for role, q in test_cases:
        print("=" * 60)
        print(f"👤 提问（角色={role}）：{q}")
        res = await rag.ask(q, user_role=role)
        print(f"🛡️ 脱敏后提问：{res['safe_query']}")
        print(f"⚙️ 检索模式：{res['retrieval_mode']} | 降级：{res['degraded']}")
        print(f"📚 检索命中切片：{res['sources']}")
        print(f"🤖 溯源回答：\n{res['answer']}\n")

    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        get_client().flush()
        print("✅ 已将脱敏后的全链路 Trace 同步至 Langfuse Cloud！")

if __name__ == "__main__":
    asyncio.run(main())
