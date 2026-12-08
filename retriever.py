import os
import numpy as np
from openai import OpenAI
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from ingest import DocumentChunk

class HybridRerankRetriever:
    def __init__(self, chunks: list[DocumentChunk]):
        self.chunks = chunks
        corpus_texts = [c.text for c in self.chunks]

        # 1. 关键词精确检索（BM25：专治政策代码 POL-HL-001 与马来语专有名词）
        tokenized_corpus = [self._tokenize(t) for t in corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 2. 语义向量检索（内存自适应架构：若配置 EMBEDDING_API_KEY 则走云端 Dense API，否则自动降级为轻量稀疏矩阵以适配 512MB 容器）
        self.embed_api_key = os.getenv("EMBEDDING_API_KEY")
        self.embed_base_url = os.getenv("EMBEDDING_BASE_URL", "https://openai.com")
        self.embed_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

        if self.embed_api_key:
            self.embed_client = OpenAI(api_key=self.embed_api_key, base_url=self.embed_base_url)
            res = self.embed_client.embeddings.create(input=corpus_texts, model=self.embed_model)
            self.chunk_embeddings = np.array([item.embedding for item in res.data], dtype=np.float32)
            self.use_dense_api = True
        else:
            self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
            self.tfidf_matrix = self.vectorizer.fit_transform(corpus_texts).toarray().astype(np.float32)
            self.use_dense_api = False

    def _tokenize(self, text: str) -> list[str]:
        return text.lower().replace("(", " ").replace(")", " ").split()

    def search(self, query: str, user_role: str = "public", top_k: int = 2) -> list[tuple[DocumentChunk, float]]:
        # 安全防线：元数据权限预过滤 (OWASP LLM08)
        allowed_indices = [
            i for i, c in enumerate(self.chunks)
            if user_role == "vip_staff" or c.access_level == "public"
        ]
        if not allowed_indices:
            return []

        # 第 1 路：BM25 关键词排名
        bm25_scores = self.bm25.get_scores(self._tokenize(query))
        bm25_ranked = sorted(allowed_indices, key=lambda idx: bm25_scores[idx], reverse=True)

        # 第 2 路：向量余弦相似度排名（Dense API 或 512MB 轻量矩阵）
        if self.use_dense_api:
            q_res = self.embed_client.embeddings.create(input=[query], model=self.embed_model)
            query_vec = np.array(q_res.data[0].embedding, dtype=np.float32)
            vec_scores = np.dot(self.chunk_embeddings, query_vec)
        else:
            query_vec = self.vectorizer.transform([query]).toarray()[0].astype(np.float32)
            vec_scores = np.dot(self.tfidf_matrix, query_vec)

        vec_ranked = sorted(allowed_indices, key=lambda idx: vec_scores[idx], reverse=True)

        # RRF 倒数排序融合 (k=60)
        rrf_k = 60
        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_ranked, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
        for rank, idx in enumerate(vec_ranked, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        top_indices = sorted(rrf_scores.keys(), key=lambda idx: rrf_scores[idx], reverse=True)[:top_k]
        return [(self.chunks[idx], float(rrf_scores[idx])) for idx in top_indices]
