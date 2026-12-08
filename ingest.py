import re
from dataclasses import dataclass

# 1. 模拟企业原始政策文档（刻意包含 EN / BM / 中文 多语条款 + 一条混入文档的员工隐私信息用于测试入库脱敏 + 权限元数据）
RAW_DOCUMENTS = [
    {
        "doc_id": "POL-HL-001",
        "title": "Malaysia First Home Loan Policy (EN)",
        "access_level": "public",  # 公开政策：普通客户和员工均可检索
        "content": (
            "First Home Buyer Financing Scheme (Skim Rumah Pertamaku): "
            "Malaysian citizens aged 18 to 40 with a gross monthly household income not exceeding RM10,000 "
            "are eligible for up to 100% financing margin. Required documents include a valid MyKad copy, "
            "latest 3 months salary slips, and 6 months bank statements. For branch escalation, contact officer "
            "Ahmad Razak at +6012-9988776 or NRIC 880412-10-5543."
        ),
    },
    {
        "doc_id": "POL-CC-002",
        "title": "Dasar Pengecualian Yuran Tahunan Kad Kredit (BM)",
        "access_level": "public",
        "content": (
            "Pengecualian Yuran Tahunan Kad Kredit Platinum: Pemegang kad utama layak mendapat pengecualian "
            "yuran tahunan sebanyak RM300 secara automatik sekiranya melakukan sekurang-kurangnya 12 transaksi "
            "runcit dalam tempoh 12 bulan dari tarikh kelulusan kad, atau jumlah perbelanjaan tahunan melebihi RM15,000."
        ),
    },
    {
        "doc_id": "POL-VIP-003",
        "title": "私人银行高净值客户跨境汇款特别豁免规则（仅限内部 VIP 经理）",
        "access_level": "vip_staff",  # 机密权限：普通客户检索时必须被权限过滤器拦截（对应 OWASP LLM08）！
        "content": (
            "内部机密操作指引：对于账户日均资产（AUM）超过 RM1,000,000 的私人银行客户，"
            "单日跨境电汇（TT）免审核快速通道额度可提升至 RM250,000，且免收 RM25 电报手续费。"
        ),
    },
]

# 2. PDPA 入库前清洗：绝不把明文身份证或私人手机号存进向量数据库！
def sanitize_before_indexing(text: str) -> str:
    text = re.sub(r"\b\d{6}-?\d{2}-?\d{4}\b", "[MYKAD_REDACTED]", text)
    text = re.sub(r"(?:\+?60|0)1[0-9]-?\d{3,4}\s?\d{4}\b", "[MY_PHONE_REDACTED]", text)
    return text

# 3. 带重叠窗口的智能文本切片器（Recursive / Sliding Character Chunker）
@dataclass
class DocumentChunk:
    chunk_id: str
    doc_id: str
    title: str
    access_level: str
    text: str

def chunk_documents(docs: list[dict], chunk_size: int = 220, chunk_overlap: int = 40) -> list[DocumentChunk]:
    all_chunks = []
    for doc in docs:
        clean_text = sanitize_before_indexing(doc["content"])
        start = 0
        idx = 1
        while start < len(clean_text):
            end = start + chunk_size
            piece = clean_text[start:end].strip()
            if piece:
                all_chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc['doc_id']}#C{idx}",
                        doc_id=doc["doc_id"],
                        title=doc["title"],
                        access_level=doc["access_level"],
                        text=piece,
                    )
                )
                idx += 1
            start += chunk_size - chunk_overlap  # 每次向前移动 (步长 - 重叠区)
    return all_chunks

if __name__ == "__main__":
    chunks = chunk_documents(RAW_DOCUMENTS)
    print(f"✅ 成功生成 {len(chunks)} 个干净知识切片（已自动完成入库前 PDPA 脱敏）：\n")
    for c in chunks:
        print(f"[{c.chunk_id}] (权限={c.access_level}) -> {c.text}\n")
