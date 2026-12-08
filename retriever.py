import numpy as np
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi
from ingest import DocumentChunk

class HybridRerankRetriever:
    def __init__(self, chunks: list[DocumentChunk]):
        self.chunks = chunks
        corpus_texts = [c.text for c in self.chunks]

        # 1. 真·多语种 Dense Embedding（ONNX 轻量化引擎，支持 EN / BM / 中文 跨语言语义检索）
        self.embed_model = TextEmbedding(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        self.chunk_embeddings = np.array(list(self.embed_model.embed(corpus_texts)))

        # 2. BM25 关键词精确检索（专治政策代码 POL-HL-001 与马来语专有名词）
        tokenized_corpus = [self._tokenize(t) for t in corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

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

        # 第 2 路：Dense Embedding 语义向量余弦相似度排名
        query_vec = list(self.embed_model.embed([query]))[0]
        vec_scores = np.dot(self.chunk_embeddings, query_vec)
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
