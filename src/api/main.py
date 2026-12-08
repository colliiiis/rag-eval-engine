import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Protocol

import numpy as np
from fastapi import FastAPI, HTTPException

from api.schemas import AskRequest, AskResponse
from generation.generator import RAGGenerator
from generation.schemas import RAGResponse
from ingestion.schemas import Chunk
from monitoring.tracker import TelemetryTracker
from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever
from retrieval.hybrid import HybridRerankRetriever
from retrieval.schemas import RetrievedChunk


class RAGEngineProtocol(Protocol):
    tracker: TelemetryTracker

    def answer(self, request: AskRequest) -> AskResponse: ...


class ProductionRAGEngine:
    def __init__(
        self,
        chunks_path: Path = Path("data/processed/chunks_markdown.jsonl"),
        cache_path: Path = Path("data/processed/embeddings_md.npy"),
        enable_reranker: bool = True,
    ) -> None:
        with chunks_path.open(encoding="utf-8") as f:
            self.chunks = [Chunk.model_validate_json(line) for line in f]

        self.bm25 = BM25Retriever(self.chunks)
        self.dense = DenseRetriever(self.chunks, cache_path=cache_path)
        reranker_name = "BAAI/bge-reranker-base" if enable_reranker else None
        self.hybrid = HybridRerankRetriever(
            bm25=self.bm25, dense=self.dense, reranker_model=reranker_name
        )
        self.generator = RAGGenerator()
        self.tracker = TelemetryTracker()

        if cache_path.exists():
            self.tracker.set_corpus_embeddings(np.load(cache_path))

    def _retrieve(self, question: str, strategy: str, top_k: int) -> list[RetrievedChunk]:
        if strategy == "bm25":
            return self.bm25.retrieve(question, top_k=top_k)
        if strategy == "dense":
            return self.dense.retrieve(question, top_k=top_k)
        if strategy == "hybrid":
            return self.hybrid.retrieve(question, top_k=top_k, use_reranker=False)
        return self.hybrid.retrieve(question, top_k=top_k, candidate_pool=10, use_reranker=True)

    def answer(self, request: AskRequest) -> AskResponse:
        chunks = self._retrieve(request.question, request.strategy, request.top_k)
        rag_res: RAGResponse = self.generator.generate(request.question, chunks)

        query_vec = self.dense.model.encode([request.question], normalize_embeddings=True)[0]
        event = self.tracker.record(
            query=request.question,
            latency_ms=rag_res.latency_ms,
            prompt_tokens=rag_res.prompt_tokens,
            completion_tokens=rag_res.completion_tokens,
            query_embedding=query_vec,
        )

        return AskResponse(
            question=rag_res.question,
            answer=rag_res.answer,
            strategy_used=request.strategy,
            citations=rag_res.citations,
            latency_ms=rag_res.latency_ms,
            drift_distance=event.centroid_distance,
            is_drift_alert=event.is_drift_alert,
        )


def create_app(engine: RAGEngineProtocol | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if getattr(app.state, "engine", None) is None:
            app.state.engine = ProductionRAGEngine()
        yield

    app = FastAPI(
        title="ClickHouse Production RAG & Evaluation Engine",
        version="1.0.0",
        lifespan=lifespan,
    )
    if engine is not None:
        app.state.engine = engine

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse)
    async def ask(request: AskRequest) -> AskResponse:
        current_engine: RAGEngineProtocol | None = getattr(app.state, "engine", None)
        if current_engine is None:
            raise HTTPException(status_code=503, detail="RAG engine is not initialized")
        return await asyncio.to_thread(current_engine.answer, request)

    @app.get("/metrics")
    async def metrics() -> dict[str, float | int]:
        current_engine: RAGEngineProtocol | None = getattr(app.state, "engine", None)
        if current_engine is None:
            raise HTTPException(status_code=503, detail="RAG engine is not initialized")
        return current_engine.tracker.summary()

    return app


app = create_app()
