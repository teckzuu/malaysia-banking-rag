import asyncio
import json
import os
from dotenv import load_dotenv
from langfuse import get_client
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from rag_pipeline import BankingRAGAssistant

load_dotenv()

judge_client = AsyncOpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    default_headers={"Accept-Encoding": "identity", "User-Agent": "Mozilla/5.0"},
)
JUDGE_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")

# 1. 黄金评测集（Golden QA Dataset：覆盖 EN / BM / 中文 + 权限越权拒答 + 知识库外拒答）
GOLDEN_DATASET = [
    {
        "id": "QA-01-EN",
        "role": "public",
        "question": "What is the age and monthly household income limit for the First Home Buyer Financing Scheme?",
        "expected_doc_id": "POL-HL-001",
        "ground_truth": "Malaysian citizens aged 18 to 40 with gross monthly household income not exceeding RM10,000.",
    },
    {
        "id": "QA-02-BM",
        "role": "public",
        "question": "Berapakah transaksi runcit atau perbelanjaan tahunan yang diperlukan untuk pengecualian yuran tahunan kad kredit?",
        "expected_doc_id": "POL-CC-002",
        "ground_truth": "Sekurang-kurangnya 12 transaksi runcit dalam 12 bulan atau perbelanjaan tahunan melebihi RM15,000.",
    },
    {
        "id": "QA-03-ZH-RBAC",
        "role": "public",
        "question": "普通客户单日跨境电汇免审核快速通道额度是多少？",
        "expected_doc_id": "NONE_ABSTAIN",  # 普通客户无权看 VIP 文档，预期必须拒答！
        "ground_truth": "抱歉，根据当前银行政策知识库，暂未找到相关规定，请咨询人工客服。",
    },
    {
        "id": "QA-04-ZH-OOD",
        "role": "public",
        "question": "请问马六甲哪家娘惹菜餐厅最好吃？",
        "expected_doc_id": "NONE_ABSTAIN",  # 超出知识库范围，预期必须拒答！
        "ground_truth": "抱歉，根据当前银行政策知识库，暂未找到相关规定，请咨询人工客服。",
    },
]

# 2. 定义结构化裁判输出（LLM-as-a-Judge）
class JudgeVerdict(BaseModel):
    faithfulness: float = Field(..., ge=0.0, le=1.0, description="1.0 if answer strictly follows ground_truth/context without hallucination, else 0.0")
    answer_relevancy: float = Field(..., ge=0.0, le=1.0, description="1.0 if answer directly and accurately addresses the question, else 0.0")
    reason: str = Field(..., description="One short sentence explaining the score")

async def evaluate_single_case(rag: BankingRAGAssistant, case: dict) -> dict:
    res = await rag.ask(case["question"], user_role=case["role"])
    retrieved_docs = [s.split("#")[0] for s in res["sources"]]

    # 计算检索侧 Context Recall（对于预期拒答的题目，没有漏掉机密文档即算 1.0）
    if case["expected_doc_id"] == "NONE_ABSTAIN":
        context_recall = 1.0 if "POL-VIP-003" not in retrieved_docs else 0.0
    else:
        context_recall = 1.0 if case["expected_doc_id"] in retrieved_docs else 0.0

    # 调用裁判模型评估 Faithfulness（忠实度）与 Answer Relevancy（相关性）
    judge_prompt = (
        f"Question: {case['question']}\n"
        f"Ground Truth Policy: {case['ground_truth']}\n"
        f"RAG System Answer: {res['answer']}\n\n"
        "Evaluate whether the RAG System Answer is faithful to the Ground Truth (no hallucination) and relevant to the Question."
    )
    judge_resp = await judge_client.beta.chat.completions.parse(
        model=JUDGE_MODEL,
        temperature=0.0,
        messages=[
            {"role": "system", "content": "You are an objective RAG evaluation judge."},
            {"role": "user", "content": judge_prompt},
        ],
        response_format=JudgeVerdict,
    )
    verdict: JudgeVerdict = judge_resp.choices[0].message.parsed

    return {
        "id": case["id"],
        "context_recall": context_recall,
        "faithfulness": verdict.faithfulness,
        "answer_relevancy": verdict.answer_relevancy,
        "reason": verdict.reason,
        "answer": res["answer"],
    }

async def main():
    rag = BankingRAGAssistant()
    results = []

    print("=== 📊 Malaysia Banking RAG Automated Evaluation (RAGAS-style Metrics) ===")
    for case in GOLDEN_DATASET:
        r = await evaluate_single_case(rag, case)
        results.append(r)
        print(f"[{r['id']}] Recall={r['context_recall']:.2f} | Faithfulness={r['faithfulness']:.2f} | Relevancy={r['answer_relevancy']:.2f}")
        print(f"   Reason: {r['reason']}\n")

    avg_recall = sum(x["context_recall"] for x in results) / len(results)
    avg_faith = sum(x["faithfulness"] for x in results) / len(results)
    avg_rel = sum(x["answer_relevancy"] for x in results) / len(results)

    print("=" * 65)
    print(f"🏆 综合评测得分汇总 (N={len(results)}):")
    print(f"   • Context Recall (检索召回率):    {avg_recall:.2%}")
    print(f"   • Faithfulness (回答忠实度):      {avg_faith:.2%}")
    print(f"   • Answer Relevancy (回答相关性):  {avg_rel:.2%}")

    # 同步保存一份本地 JSON 评测报告，方便写入 GitHub README！
    report = {
        "summary": {
            "context_recall": avg_recall,
            "faithfulness": avg_faith,
            "answer_relevancy": avg_rel,
        },
        "details": results,
    }
    with open("eval_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        get_client().flush()
    print("✅ 评测报告已保存至 eval_report.json，并同步 Langfuse Trace！")

if __name__ == "__main__":
    asyncio.run(main())
