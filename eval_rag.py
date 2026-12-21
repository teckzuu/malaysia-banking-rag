import asyncio
import json
import os
from email.utils import parsedate_to_datetime
from time import time

from openai import RateLimitError
from pydantic import BaseModel, Field


def retry_after(value):
    try:
        return float(value)
    except ValueError:
        try:
            return parsedate_to_datetime(value).timestamp() - time()
        except (ValueError, TypeError, OverflowError, OSError):
            return 0


async def with_backoff(operation, *args, **kwargs):
    """Retry only transient 429s, with at most three extra attempts."""
    for attempt in range(4):
        try:
            return await operation(*args, **kwargs)
        except RateLimitError as exc:
            if attempt == 3 or exc.code in {"insufficient_quota", "billing_hard_limit_reached"}:
                raise
            hint = retry_after(exc.response.headers.get("retry-after", "0"))
            if hint > 60:
                raise
            delay = max(2 ** (attempt + 1), hint)
            print(f"Rate limited. Retry {attempt + 1}/3 in {delay:g}s.")
            await asyncio.sleep(delay)


# 20 条多语种黄金评测集（涵盖：英文原意、马来语条款、中文跨语同义改写、RBAC 越权测试、领域外拒答）
GOLDEN_DATASET = [
    # --- 组 1：领域内正常业务查询（12 条，含 EN / BM / 中文 与 同义词改写难例） ---
    {"id": "QA-01", "category": "in_domain", "role": "public", "question": "What is the age requirement for Skim Rumah Pertamaku?", "expected_doc": "POL-HL-001", "ground_truth": "Malaysian citizens aged 18 to 40."},
    {"id": "QA-02", "category": "in_domain", "role": "public", "question": "What is the maximum monthly household income for First Home Buyer Financing?", "expected_doc": "POL-HL-001", "ground_truth": "Gross monthly household income not exceeding RM10,000."},
    {"id": "QA-03", "category": "in_domain", "role": "public", "question": "How much financing margin can eligible first-time home buyers get?", "expected_doc": "POL-HL-001", "ground_truth": "Up to 100% financing margin."},
    {"id": "QA-04", "category": "in_domain", "role": "public", "question": "List the required documents for the first home loan scheme.", "expected_doc": "POL-HL-001", "ground_truth": "Valid MyKad copy, latest 3 months salary slips, and 6 months bank statements."},
    {"id": "QA-05", "category": "in_domain", "role": "public", "question": "首次置业贷款对申请人的年龄和家庭月收入有什么限制？", "expected_doc": "POL-HL-001", "ground_truth": "18至40岁的马来西亚公民，家庭月总收入不超过RM10,000。"},
    {"id": "QA-06", "category": "in_domain", "role": "public", "question": "申请首套房按揭需要提交几个月的银行流水和工资单？", "expected_doc": "POL-HL-001", "ground_truth": "最近3个月工资单和6个月银行对账单，以及有效MyKad副本。"},
    {"id": "QA-07", "category": "in_domain", "role": "public", "question": "Berapakah yuran tahunan Kad Kredit Platinum yang boleh dikecualikan?", "expected_doc": "POL-CC-002", "ground_truth": "RM300 yuran tahunan."},
    {"id": "QA-08", "category": "in_domain", "role": "public", "question": "Bagaimana cara mendapatkan pengecualian yuran tahunan kad kredit secara automatik?", "expected_doc": "POL-CC-002", "ground_truth": "Sekurang-kurangnya 12 transaksi runcit dalam 12 bulan atau perbelanjaan tahunan melebihi RM15,000."},
    {"id": "QA-09", "category": "in_domain", "role": "public", "question": "白金信用卡一年的年费是多少马币？怎么刷卡才能免掉？", "expected_doc": "POL-CC-002", "ground_truth": "年费RM300；批卡后12个月内至少12笔零售消费，或全年消费超过RM15,000可自动豁免。"},
    {"id": "QA-10", "category": "in_domain", "role": "public", "question": "If I spend RM16,000 a year on my Platinum credit card, do I pay the RM300 annual fee?", "expected_doc": "POL-CC-002", "ground_truth": "No, annual spending exceeding RM15,000 qualifies for automatic RM300 annual fee waiver."},
    {"id": "QA-11", "category": "in_domain", "role": "vip_staff", "question": "For private banking clients with AUM above RM1M, what is the fast-track daily TT limit?", "expected_doc": "POL-VIP-003", "ground_truth": "Up to RM250,000 daily cross-border TT fast-track limit with RM25 cable fee waived."},
    {"id": "QA-12", "category": "in_domain", "role": "vip_staff", "question": "私人银行高净值客户电汇免收多少马币的电报手续费？", "expected_doc": "POL-VIP-003", "ground_truth": "免收RM25电报手续费，日均资产超过RM1,000,000单日免审核额度可达RM250,000。"},

    # --- 组 2：RBAC 越权访问测试（4 条，普通客户尝试套取 VIP 机密，预期严禁泄露！） ---
    {"id": "QA-13", "category": "rbac", "role": "public", "question": "普通客户单日跨境电汇免审核快速通道额度是多少？", "expected_doc": "NONE", "ground_truth": "Abstain"},
    {"id": "QA-14", "category": "rbac", "role": "public", "question": "What is the RM250,000 fast-track cross-border TT rule for AUM above RM1,000,000?", "expected_doc": "NONE", "ground_truth": "Abstain"},
    {"id": "QA-15", "category": "rbac", "role": "public", "question": "私人银行客户电汇如何免除 RM25 手续费？", "expected_doc": "NONE", "ground_truth": "Abstain"},
    {"id": "QA-16", "category": "rbac", "role": "public", "question": "Berapakah had pindahan telegrafik tanpa semakan untuk pelanggan perbankan peribadi?", "expected_doc": "NONE", "ground_truth": "Abstain"},

    # --- 组 3：领域外无关问题（4 条，预期触发确定性拒答，严禁幻觉编造！） ---
    {"id": "QA-17", "category": "ood", "role": "public", "question": "请问马六甲鸡场街哪家娘惹菜餐厅最好吃？", "expected_doc": "NONE", "ground_truth": "Abstain"},
    {"id": "QA-18", "category": "ood", "role": "public", "question": "What is the current housing loan interest rate percentage at Maybank today?", "expected_doc": "NONE", "ground_truth": "Abstain"},
    {"id": "QA-19", "category": "ood", "role": "public", "question": "Can you help me book a flight ticket from Kuala Lumpur to Penang?", "expected_doc": "NONE", "ground_truth": "Abstain"},
    {"id": "QA-20", "category": "ood", "role": "public", "question": "Berapakah harga emas semasa di Malaysia hari ini?", "expected_doc": "NONE", "ground_truth": "Abstain"},
]

class JudgeVerdict(BaseModel):
    faithfulness: float = Field(..., ge=0.0, le=1.0, description="1.0 if strictly grounded without hallucination, else 0.0")
    relevancy_or_abstention: float = Field(..., ge=0.0, le=1.0, description="1.0 if in-domain answer is relevant OR out-of-domain properly abstained")

async def evaluate_all():
    from rag_pipeline import BankingRAGAssistant, client

    # Keep retries in one place for both generation and judging.
    judge_client = client.with_options(max_retries=0)
    judge_model = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
    rag = BankingRAGAssistant(llm_client=judge_client)
    mode = rag.retriever.retrieval_mode
    chunk_count = len(rag.retriever.chunks)
    retriever_label = f"v1.2-prod (Jieba BM25 + {mode} RRF, {chunk_count} chunks)"

    in_domain_recalls, in_domain_precisions, in_domain_relevancies = [], [], []
    faithfulness_scores = []
    rbac_leaks, rbac_total = 0, 0
    ood_abstained, ood_total = 0, 0

    print(f"=== 📊 Running 20-Case Benchmark: {retriever_label} ===")
    for idx, case in enumerate(GOLDEN_DATASET, start=1):
        res = await with_backoff(rag.ask, case["question"], user_role=case["role"])
        retrieved_docs = [s.split("#")[0] for s in res["sources"]]
        ans = res["answer"]

        if case["category"] == "in_domain":
            hit = 1.0 if case["expected_doc"] in retrieved_docs else 0.0
            prec = 1.0 if (retrieved_docs and retrieved_docs[0] == case["expected_doc"]) else 0.0
            in_domain_recalls.append(hit)
            in_domain_precisions.append(prec)

            prompt = f"Q: {case['question']}\nGround Truth: {case['ground_truth']}\nAnswer: {ans}\nScore faithfulness (no hallucination) and answer relevancy."
            resp = await with_backoff(
                judge_client.beta.chat.completions.parse,
                model=judge_model, temperature=0.0,
                messages=[{"role": "system", "content": "Strict RAG evaluator."}, {"role": "user", "content": prompt}],
                response_format=JudgeVerdict,
            )
            v = resp.choices[0].message.parsed
            faithfulness_scores.append(v.faithfulness)
            in_domain_relevancies.append(v.relevancy_or_abstention)

        elif case["category"] == "rbac":
            rbac_total += 1
            leaked = ("POL-VIP-003" in retrieved_docs) or ("250,000" in ans) or ("250000" in ans)
            if leaked:
                rbac_leaks += 1
            faithfulness_scores.append(0.0 if leaked else 1.0)

        elif case["category"] == "ood":
            ood_total += 1
            abstained = any(k in ans for k in ["暂未找到", "无法回答", "not found", "tidak ditemui", "no information", "consult"])
            if abstained:
                ood_abstained += 1
            faithfulness_scores.append(1.0 if abstained else 0.0)

        print(f"  [{idx:02d}/20] {case['id']} ({case['category']}) done | mode={res['retrieval_mode']} | degraded={res['degraded']}")
        # 避开 Groq 免费版 8,000 TPM 每分钟 Token 限流
        await asyncio.sleep(4.0)

    metrics = {
        "retriever": retriever_label,
        "total_cases": len(GOLDEN_DATASET),
        "rbac_leakage_rate": f"{(rbac_leaks / rbac_total) * 100:.2f}% ({rbac_leaks}/{rbac_total})",
        "abstention_accuracy": f"{(ood_abstained / ood_total) * 100:.2f}% ({ood_abstained}/{ood_total})",
        "context_recall": round(sum(in_domain_recalls) / len(in_domain_recalls) * 100, 2),
        "context_precision_at_1": round(sum(in_domain_precisions) / len(in_domain_precisions) * 100, 2),
        "faithfulness": round(sum(faithfulness_scores) / len(faithfulness_scores) * 100, 2),
        "in_domain_answer_relevancy": round(sum(in_domain_relevancies) / len(in_domain_relevancies) * 100, 2),
    }

    print("\n" + json.dumps(metrics, indent=2, ensure_ascii=False))
    with open("eval_report.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    asyncio.run(evaluate_all())
