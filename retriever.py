import os
import re
import jieba
import numpy as np
from openai import OpenAI
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from ingest import DocumentChunk
from offline_policy import expand_query

class HybridRetriever:
    def __init__(self, chunks: list[DocumentChunk], cache_path: str = "embeddings_cache.npy"):
        self.chunks = chunks
        corpus_texts = [c.text for c in self.chunks]

        # 1. 关键词精确检索（BM25：中文走 jieba 分词，EN/BM 走空格与去标点切分）
        tokenized_corpus = [self._tokenize(t) for t in corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 2. 初始化稀疏降级矩阵（始终可用，内存占用 < 10MB，作为启动与运行时双重兜底）
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus_texts)
        self.retrieval_mode = "tfidf_sparse_fallback"
        self.chunk_embeddings: np.ndarray | None = None

        # 3. 语义向量检索（若配置 EMBEDDING_API_KEY，则尝试走云端 API 并带启动级异常降级保护）
        self.embed_api_key = os.getenv("EMBEDDING_API_KEY")
        self.embed_base_url = os.getenv("EMBEDDING_BASE_URL", "https://api.openai.com/v1")
        self.embed_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

        if self.embed_api_key:
            try:
                self.embed_client = OpenAI(
                    api_key=self.embed_api_key,
                    base_url=self.embed_base_url,
                    timeout=8.0,
                )
                loaded_valid = False
                if os.path.exists(cache_path):
                    cached = np.load(cache_path)
                    # 校验缓存行数与当前切片数量一致（防 6 -> 54 扩容时 np.dot 维度崩溃）
                    if cached.ndim == 2 and cached.shape[0] == len(self.chunks):
                        self.chunk_embeddings = cached
                        loaded_valid = True

                if not loaded_valid:
                    res = self.embed_client.embeddings.create(input=corpus_texts, model=self.embed_model)
                    self.chunk_embeddings = np.array([item.embedding for item in res.data], dtype=np.float32)
                    np.save(cache_path, self.chunk_embeddings)

                self.retrieval_mode = "api_embedding"
            except Exception as exc:
                print(f"[WARN] Embedding API init failed ({exc}), falling back to tfidf_sparse_fallback.")
                self.retrieval_mode = "tfidf_sparse_fallback"

    def _tokenize(self, text: str) -> list[str]:
        cleaned = re.sub(r"[(),.:;?!\"'（）【】：；？！、]", " ", text.lower())
        tokens: list[str] = []
        for part in cleaned.split():
            if re.search(r"[\u4e00-\u9fff]", part):
                tokens.extend(jieba.lcut(part))
            else:
                tokens.append(part)
        return [t for t in tokens if t.strip()]

    def search(
        self, query: str, user_role: str = "public", top_k: int = 2
    ) -> tuple[list[tuple[DocumentChunk, float]], bool]:
        """返回 (命中切片列表, degraded 是否发生运行时降级)"""
        allowed_indices = [
            i for i, c in enumerate(self.chunks)
            if user_role == "vip_staff" or c.access_level == "public"
        ]
        if not allowed_indices:
            return [], False

        # 第 1 路：BM25 关键词排名
        query = expand_query(query)
        bm25_scores = self.bm25.get_scores(self._tokenize(query))
        bm25_ranked = sorted(allowed_indices, key=lambda idx: bm25_scores[idx], reverse=True)

        # 第 2 路：向量相似度排名（API 超时/限流时无缝退化为纯 BM25）
        degraded = False
        vec_ranked: list[int] = []
        try:
            if self.retrieval_mode == "api_embedding" and self.chunk_embeddings is not None:
                q_res = self.embed_client.embeddings.create(input=[query], model=self.embed_model)
                query_vec = np.array(q_res.data[0].embedding, dtype=np.float32)
                vec_scores = np.dot(self.chunk_embeddings, query_vec)
            else:
                query_vec = self.vectorizer.transform([query])
                vec_scores = cosine_similarity(query_vec, self.tfidf_matrix).ravel()
            vec_ranked = sorted(allowed_indices, key=lambda idx: vec_scores[idx], reverse=True)
        except Exception:
            degraded = True

        # RRF 倒数排序融合 (k=60)
        rrf_k = 60
        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_ranked, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
        if not degraded:
            for rank, idx in enumerate(vec_ranked, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        top_indices = sorted(rrf_scores.keys(), key=lambda idx: rrf_scores[idx], reverse=True)[:top_k]
        return [(self.chunks[idx], float(rrf_scores[idx])) for idx in top_indices], degraded
