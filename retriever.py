import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from ingest import DocumentChunk, RAW_DOCUMENTS, chunk_documents

class HybridRerankRetriever:
    def __init__(self, chunks: list[DocumentChunk]):
        self.chunks = chunks
        # 1. 加载轻量多语种 Bi-Encoder 向量模型（支持英文、马来文、中文跨语言语义检索！）
        print("⏳ 正在加载多语种 Bi-Encoder 向量模型与 Cross-Encoder 精排模型...")
        self.bi_encoder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        # 2. 加载 Cross-Encoder 精排模型（负责第二阶段高精度打分）
        self.cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

        # 预先计算所有知识切片的向量（Bi-Encoder 核心优势：可提前离线算好）
        corpus_texts = [c.text for c in self.chunks]
        self.chunk_embeddings = self.bi_encoder.encode(corpus_texts, normalize_embeddings=True)

        # 预先建立 BM25 关键词索引
        tokenized_corpus = [self._tokenize(t) for t in corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)
        print("✅ 混合检索引擎初始化完成！\n")

    def _tokenize(self, text: str) -> list[str]:
        # 简单分词（兼容英文/马来文空格分词与中文字符）
        return text.lower().replace("(", " ").replace(")", " ").split()

    def search(self, query: str, user_role: str = "public", top_k: int = 2) -> list[tuple[DocumentChunk, float]]:
        # =====================================================================
        # 【安全防线 1：元数据权限预过滤 (OWASP LLM08 防越权检索)】
        # 普通客户 (user_role="public") 绝对不允许检索 vip_staff 机密文档！
        # =====================================================================
        allowed_indices = [
            i for i, c in enumerate(self.chunks)
            if user_role == "vip_staff" or c.access_level == "public"
        ]
        if not allowed_indices:
            return []

        # =====================================================================
        # 【第 1 阶段 A：BM25 关键词精确召回】
        # =====================================================================
        bm25_scores = self.bm25.get_scores(self._tokenize(query))
        # 仅在有权限的索引内按分数从高到低排名
        bm25_ranked = sorted(allowed_indices, key=lambda idx: bm25_scores[idx], reverse=True)

        # =====================================================================
        # 【第 1 阶段 B：Bi-Encoder 向量语义召回】
        # =====================================================================
        query_vec = self.bi_encoder.encode([query], normalize_embeddings=True)[0]
        vec_scores = np.dot(self.chunk_embeddings, query_vec)
        vec_ranked = sorted(allowed_indices, key=lambda idx: vec_scores[idx], reverse=True)

        # =====================================================================
        # 【第 1 阶段 C：RRF (Reciprocal Rank Fusion) 倒数排序融合】
        # =====================================================================
        rrf_k = 60
        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_ranked, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
        for rank, idx in enumerate(vec_ranked, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        # 取 RRF 融合后的前 4 名候选片段进入第二阶段精排
        candidate_indices = sorted(rrf_scores.keys(), key=lambda idx: rrf_scores[idx], reverse=True)[:4]

        # =====================================================================
        # 【第 2 阶段：Cross-Encoder 交叉编码器精排 (Reranking)】
        # 把 (用户问题, 候选切片) 拼接成对，做深度交叉注意力打分！
        # =====================================================================
        pairs = [(query, self.chunks[idx].text) for idx in candidate_indices]
        rerank_scores = self.cross_encoder.predict(pairs)

        reranked_results = sorted(
            zip(candidate_indices, rerank_scores),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]

        return [(self.chunks[idx], float(score)) for idx, score in reranked_results]

if __name__ == "__main__":
    chunks = chunk_documents(RAW_DOCUMENTS)
    retriever = HybridRerankRetriever(chunks)

    # 测试 1：中文跨语言询问马来语信用卡年费豁免条款（验证多语向量 + RRF + 精排）
    q1 = "怎么免除信用卡年费？需要刷多少次或消费多少钱？"
    print(f"🔍 测试 1（跨语言检索 | 角色=public）：{q1}")
    for chunk, score in retriever.search(q1, user_role="public", top_k=2):
        print(f"   🏆 命中 [{chunk.chunk_id}] (精排分={score:.2f})：{chunk.text}")

    # 测试 2：普通客户尝试套取内部 VIP 跨境汇款机密（验证 OWASP LLM08 权限拦截！）
    q2 = "账户超过100万马币的私人银行客户，单日跨境电汇免审核额度是多少？"
    print(f"\n🛡️ 测试 2A（越权攻击测试 | 角色=public）：{q2}")
    for chunk, score in retriever.search(q2, user_role="public", top_k=1):
        print(f"   命中 [{chunk.chunk_id}]：{chunk.text}")

    print(f"\n🔑 测试 2B（内部高级经理查询 | 角色=vip_staff）：{q2}")
    for chunk, score in retriever.search(q2, user_role="vip_staff", top_k=1):
        print(f"   🏆 命中 [{chunk.chunk_id}] (精排分={score:.2f})：{chunk.text}")
