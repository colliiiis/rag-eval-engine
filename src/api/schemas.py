from typing import Literal

from pydantic import BaseModel, Field

from generation.schemas import Citation


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    strategy: Literal["bm25", "dense", "hybrid", "hybrid_rerank"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=10)


class AskResponse(BaseModel):
    question: str
    answer: str
    strategy_used: str
    citations: list[Citation]
    latency_ms: float
    drift_distance: float
    is_drift_alert: bool