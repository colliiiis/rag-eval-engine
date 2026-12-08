import re

from rank_bm25 import BM25Okapi

from ingestion.schemas import Chunk
from retrieval.schemas import RetrievedChunk


def simple_code_tokenize(text: str) -> list[str]:
    """Splits text preserving snake_case and CamelCase identifiers."""
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        tokenized_corpus = [simple_code_tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        tokenized_query = simple_code_tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        return [
            RetrievedChunk(
                chunk=self.chunks[idx],
                score=float(scores[idx]),
                retriever_name="bm25",
            )
            for idx in top_indices
        ]
