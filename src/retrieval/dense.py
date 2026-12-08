from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from config import settings
from ingestion.schemas import Chunk
from retrieval.schemas import RetrievedChunk


class DenseRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        model_name: str = "BAAI/bge-small-en-v1.5",
        collection_name: str = "clickhouse_docs",
        cache_path: Path | None = Path("data/processed/embeddings_md.npy"),
        qdrant_url: str | None = None,
    ) -> None:
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        self.collection_name = collection_name

        dim = self.model.get_sentence_embedding_dimension()
        if dim is None:
            raise ValueError(f"Could not determine embedding dimension for {model_name}")

        target_url = qdrant_url if qdrant_url is not None else settings.qdrant_url
        self.client = QdrantClient(url=target_url) if target_url else QdrantClient(":memory:")

        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

        embeddings: np.ndarray[Any, Any]
        if cache_path is not None and cache_path.exists():
            embeddings = np.load(cache_path)
            if len(embeddings) != len(chunks):
                embeddings = self._encode_and_save(chunks, cache_path)
        else:
            embeddings = self._encode_and_save(chunks, cache_path)

        points = [
            PointStruct(
                id=idx,
                vector=embeddings[idx].tolist(),
                payload={"chunk_idx": idx},
            )
            for idx in range(len(chunks))
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)

    def _encode_and_save(
        self, chunks: list[Chunk], cache_path: Path | None
    ) -> np.ndarray[Any, Any]:
        texts = [c.text for c in chunks]
        embeddings: np.ndarray[Any, Any] = self.model.encode(
            texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
        )
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, embeddings)
        return embeddings

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        query_vec = self.model.encode([query], normalize_embeddings=True)[0].tolist()
        hits = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            limit=top_k,
        ).points

        results: list[RetrievedChunk] = []
        for hit in hits:
            if hit.payload is None:
                continue
            chunk_idx = int(hit.payload["chunk_idx"])
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[chunk_idx],
                    score=float(hit.score),
                    retriever_name="dense",
                )
            )
        return results
