from pydantic import BaseModel, Field


class Document(BaseModel):
    doc_id: str = Field(..., description="Relative file path used as unique document identifier")
    title: str = Field(..., description="Document H1 title or filename")
    content: str = Field(..., description="Cleaned markdown content")
    source_url: str = Field(..., description="Public URL to ClickHouse documentation")


class Chunk(BaseModel):
    chunk_id: str = Field(..., description="Unique chunk identifier: {doc_id}::chunk_{idx}")
    doc_id: str = Field(..., description="Parent document ID for retrieval metrics")
    text: str = Field(..., description="Chunk text with optional header context")
    metadata: dict[str, str | int] = Field(default_factory=dict)
    token_count: int = Field(..., description="Exact token count via tiktoken")
