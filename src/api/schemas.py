import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from generation.schemas import Citation


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    strategy: Literal["bm25", "dense", "hybrid", "hybrid_rerank"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def sanitize_unicode(cls, v: str) -> str:
        norm = unicodedata.normalize("NFKC", v)
        cleaned = re.sub(r"[\u200b-\u200f\ufeff\x00-\x08\x0b\x0c\x0e-\x1f]", "", norm).strip()
        if len(cleaned) < 3:
            raise ValueError("Question must contain at least 3 visible characters")
        return cleaned


class AskResponse(BaseModel):
    question: str
    answer: str
    strategy_used: str
    citations: list[Citation]
    latency_ms: float
    drift_distance: float
    is_drift_alert: bool
