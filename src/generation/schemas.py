from pydantic import BaseModel, Field


class Citation(BaseModel):
    doc_id: str
    section: str = ""
    source_url: str = ""
    score: float


class RAGResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
