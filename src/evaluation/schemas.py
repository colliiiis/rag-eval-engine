from pydantic import BaseModel, Field


class EvalSample(BaseModel):
    question_id: str
    question: str = Field(..., description="Realistic technical question about ClickHouse")
    ground_truth_answer: str = Field(..., description="Concise factual answer grounded in doc")
    relevant_doc_ids: list[str] = Field(..., description="List of target doc_id(s)")
    evidence_quote: str = Field(..., description="Key fact or substring from the document")
    category: str = Field(..., description="Top-level docs folder")


class RetrievalMetrics(BaseModel):
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr_at_5: float
    num_queries: int
