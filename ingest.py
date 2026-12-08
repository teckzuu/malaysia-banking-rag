import re
from dataclasses import dataclass

# 6 份完整马来西亚数字银行政策文档（chunk_size=220 下切出 50+ 语义完整切片）
RAW_DOCUMENTS = [
    {
        "doc_id": "POL-HL-001",
        "title": "Malaysia First Home Loan Policy (EN)",
        "access_level": "public",
        "content": (
            "Section 1: Overview and Eligibility. First Home Buyer Financing Scheme (Skim Rumah Pertamaku): "
            "Malaysian citizens aged 18 to 40 with a gross monthly household income not exceeding RM10,000 "
            "are eligible for up to 100% financing margin. Applicants must be first-time residential property "
            "buyers purchasing either completed properties or properties under construction in Malaysia. "
            "Section 2: Property Valuation and Tenure. Eligible residential property value ranges from RM100,000 "
            "to RM500,000. Maximum financing tenure is up to 35 years or until the applicant reaches age 70, "
            "whichever comes first. Joint applicants are permitted provided both meet the age and first-home criteria. "
            "Section 3: Required Documentation. Required documents include a valid MyKad copy, "
            "latest 3 months salary slips, and 6 months bank statements, alongside the signed Sale and Purchase "
            "Agreement (SPA) or booking receipt and latest EPF statement. "
            "Section 4: Interest Rates and Fees. Financing is pegged to the Standardized Base Rate (SBR) plus a "
            "credit spread determined by Debt Service Ratio (DSR) assessment, which must not exceed 60% for net "
            "income below RM5,000. Stamp duty exemptions apply under current Malaysian government budget guidelines. "
            "Section 5: Escalation Contact. For branch escalation, contact officer Ahmad Razak at "
            "+6012-9988776 or NRIC 880412-10-5543 during standard Kuala Lumpur banking hours."
        ),
    },
    {
        "doc_id": "POL-CC-002",
        "title": "Dasar Pengecualian Yuran Tahunan Kad Kredit (BM)",
        "access_level": "public",
        "content": (
            "Bahagian 1: Kelayakan Pengecualian Automatik. Pengecualian Yuran Tahunan Kad Kredit Platinum: "
            "Pemegang kad utama layak mendapat pengecualian yuran tahunan sebanyak RM300 secara automatik "
            "sekiranya melakukan sekurang-kurangnya 12 transaksi runcit dalam tempoh 12 bulan dari tarikh kelulusan kad, "
            "atau jumlah perbelanjaan tahunan melebihi RM15,000. "
            "Bahagian 2: Transaksi Yang Layak dan Tidak Layak. Transaksi runcit merangkumi pembelian barangan runcit, "
            "petrol, makan di restoran, e-dagang, dan pembayaran bil utiliti dalam dan luar negara. "
            "Walau bagaimanapun, pendahuluan tunai (cash advance), pindahan baki, pelan ansuran mudah (EPP), "
            "caj kewangan, dan fi lewat bayar tidak dikira dalam pengiraan 12 transaksi atau had RM15,000 tersebut. "
            "Bahagian 3: Kad Tambahan dan Rayuan. Kad tambahan pertama dikecualikan yuran tahunan sepanjang hayat, "
            "manakala kad tambahan kedua dan seterusnya dikenakan fi RM100 setahun. Sekiranya syarat automatik tidak "
            "dipenuhi, pemegang kad boleh membuat permohonan tebusan mata ganjaran sebanyak 30,000 mata untuk mengecualikan "
            "yuran tahunan RM300 melalui aplikasi perbankan mudah alih dalam tempoh 30 hari dari tarikh penyata. "
            "Bahagian 4: Caj Lewat dan Tempoh Tanpa Faedah. Tempoh tanpa faedah selama 20 hari diberikan untuk transaksi "
            "runcit baharu sekiranya baki penyata sebelumnya dibayar penuh sebelum tarikh matang."
        ),
    },
    {
        "doc_id": "POL-VIP-003",
        "title": "私人银行高净值客户跨境汇款特别豁免规则（仅限内部 VIP 经理）",
        "access_level": "vip_staff",
        "content": (
            "第一章：适用对象与资产门槛。内部机密操作指引：对于账户日均资产（AUM）超过 RM1,000,000 的私人银行客户，"
            "单日跨境电汇（TT）免审核快速通道额度可提升至 RM250,000，且免收 RM25 电报手续费。"
            "该日均资产计算周期为过去连续三个自然月的月末与日均余额平均值，涵盖马币储蓄账户、定期存款及托管理财产品。"
            "第二章：合规与反洗钱（AMLA）报备边界。虽然快速通道免除常规人工初审，但客户资金来源声明（Source of Wealth）"
            "必须已在开户档案中完成年度复核。若单笔或累计跨境汇款涉及高风险司法管辖区，系统仍会自动触发合规官二级拦截。"
            "第三章：汇率点差优惠与截止时间。VIP 客户通过专属客户经理（Relationship Manager）锁定美元、新元、英镑或人民币"
            "电汇牌价时，可享受标准柜台牌价基础上 15 个基点（15 bps）的汇率点差减免。工作日下午 3:00 前提交的指令可实现当日起息。"
            "第四章：内部保密要求。本文件仅限持证 VIP 客户经理内部查阅，严禁向普通零售客户（Public Customer）披露具体免审额度与内部审批阈值。"
        ),
    },
    {
        "doc_id": "POL-FD-004",
        "title": "Term Deposit-i & Fixed Deposit Placement Policy (EN/BM)",
        "access_level": "public",
        "content": (
            "Section 1: Minimum Placement and Tenure. Fixed Deposit (FD) and Term Deposit-i placements are available "
            "for tenures ranging from 1 month to 60 months. The minimum placement amount is RM1,000 for tenures of "
            "2 months and above, and RM5,000 for 1-month placements via online banking or branch counters. "
            "Section 2: Premature Withdrawal Rules. For placements uplifted prior to maturity date, no profit or "
            "interest shall be payable if the placement has not completed at least 3 full months. For tenures exceeding "
            "3 months uplifted prematurely, only 50% of the contracted rate is payable for completed months. "
            "Section 3: PIDM Protection. All ringgit fixed deposit accounts are protected by Perbadanan Insurans "
            "Deposit Malaysia (PIDM) up to RM250,000 per depositor per member bank. "
            "Section 4: Auto-Renewal and Maturity Instructions. Upon maturity, placements will automatically renew "
            "for the same tenure at the prevailing board rate unless upliftment instructions are submitted prior to maturity."
        ),
    },
    {
        "doc_id": "POL-PL-005",
        "title": "数字银行个人无抵押消费分期贷款指引（中文）",
        "access_level": "public",
        "content": (
            "第一条：基本申请资格。马来西亚公民或永久居民（PR），年龄介于 21 岁至 60 岁之间，受薪人士最低月总收入需达到 RM3,000，"
            "自雇人士或自由职业者需提供至少连续两年的所得税申报表（Form B）且年净收入不低于 RM48,000。"
            "第二条：融资额度与固定年利率。核准额度最低为 RM5,000，最高可达申请人月收入的 8 倍或 RM150,000（以较低者为准）。"
            "贷款期限可选 12 个月至 60 个月，采用固定平息（Flat Rate）计算，年利率介于 5.88% 至 9.50%，无任何提前清偿罚金。"
            "第三条：放款时效与违约金。通过数字银行 App 完成 e-KYC 人脸识别与电子签约后，最快可在 24 小时内将款项直接划入本人名下"
            "马来西亚本地银行储蓄账户。逾期还款将按未偿还分期本金收取每年 1% 的违约滞纳金。"
        ),
    },
    {
        "doc_id": "POL-AML-006",
        "title": "Retail Digital Banking Transfer Limits & Anti-Scam Cooling-Off Policy (EN/BM)",
        "access_level": "public",
        "content": (
            "Section 1: Standard DuitNow and Interbank GIRO Limits. Retail customers have a default daily online "
            "transfer limit of RM5,000 for DuitNow and Interbank GIRO (IBG) transactions. Customers may request a "
            "limit increase up to RM50,000 per day via the mobile banking application subject to biometric verification. "
            "Section 2: Mandatory 12-Hour Cooling-Off Period. In compliance with Bank Negara Malaysia (BNM) anti-scam "
            "directives, any upward revision of daily transfer limits or first-time device binding triggers a mandatory "
            "12-hour cooling-off period during which the previous lower limit remains enforced. "
            "Section 3: Kill Switch Emergency Freeze. Customers who suspect unauthorized account access can immediately "
            "activate the self-service Kill Switch in the app or hotline to suspend all outgoing digital transactions."
        ),
    },
]

def sanitize_before_indexing(text: str) -> str:
    text = re.sub(r"\b\d{6}-?\d{2}-?\d{4}\b", "[MYKAD_REDACTED]", text)
    text = re.sub(r"(?:\+?60|0)1[0-9]-?\d{3,4}\s?\d{4}\b", "[MY_PHONE_REDACTED]", text)
    return text

@dataclass
class DocumentChunk:
    chunk_id: str
    doc_id: str
    title: str
    access_level: str
    text: str

def chunk_documents(docs: list[dict], chunk_size: int = 135, chunk_overlap: int = 30) -> list[DocumentChunk]:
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
            start += chunk_size - chunk_overlap
    return all_chunks

if __name__ == "__main__":
    chunks = chunk_documents(RAW_DOCUMENTS)
    print(f"✅ 成功生成 {len(chunks)} 个干净知识切片（已自动完成入库前 PDPA 脱敏）")
