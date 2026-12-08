from pydantic import BaseModel

from ingestion.schemas import Chunk


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    retriever_name: str
