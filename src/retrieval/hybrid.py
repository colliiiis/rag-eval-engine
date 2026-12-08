from sentence_transformers import CrossEncoder

from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever
from retrieval.schemas import RetrievedChunk


class HybridRerankRetriever:
    def __init__(
        self,
        bm25: BM25Retriever,
        dense: DenseRetriever,
        reranker_model: str | None = "BAAI/bge-reranker-base",
        rrf_k: int = 60,
    ) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k
        self.reranker = CrossEncoder(reranker_model) if reranker_model else None

    def _rrf_fuse(
        self,
        bm25_hits: list[RetrievedChunk],
        dense_hits: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        scores: dict[str, float] = {}
        chunk_map: dict[str, RetrievedChunk] = {}

        for rank, item in enumerate(bm25_hits, start=1):
            cid = item.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
            chunk_map[cid] = item

        for rank, item in enumerate(dense_hits, start=1):
            cid = item.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
            chunk_map[cid] = item

        sorted_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
        return [
            RetrievedChunk(
                chunk=chunk_map[cid].chunk,
                score=scores[cid],
                retriever_name="hybrid_rrf",
            )
            for cid in sorted_ids
        ]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_pool: int = 20,
        use_reranker: bool = True,
    ) -> list[RetrievedChunk]:
        bm25_hits = self.bm25.retrieve(query, top_k=candidate_pool)
        dense_hits = self.dense.retrieve(query, top_k=candidate_pool)
        fused = self._rrf_fuse(bm25_hits, dense_hits)[:candidate_pool]

        if not use_reranker or self.reranker is None or not fused:
            return fused[:top_k]

        pairs = [(query, item.chunk.text) for item in fused]
        rerank_scores = self.reranker.predict(pairs)

        reranked = [
            RetrievedChunk(
                chunk=item.chunk,
                score=float(score),
                retriever_name="hybrid_rerank",
            )
            for item, score in zip(fused, rerank_scores, strict=True)
        ]
        reranked.sort(key=lambda x: x.score, reverse=True)
        return reranked[:top_k]
