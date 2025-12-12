from __future__ import annotations

import datetime as dt
from typing import List, Optional

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    job_id: str
    status: str
    ingested: int


class SourceDocument(BaseModel):
    source: str
    page: Optional[int] = None
    chunk_id: Optional[str] = None
    text: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, description="Question to ask")
    top_k: int = Field(4, ge=1, le=20)
    use_hyde: bool = False


class AskMetadata(BaseModel):
    retrieved_count: int
    llm_model: str
    response_time_ms: float


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceDocument]
    metadata: AskMetadata


class StatsResponse(BaseModel):
    vectors: int
    documents: Optional[int] = None
    status: str = "ok"


class HealthResponse(BaseModel):
    status: str
    weaviate: str
    model: str


class ErrorResponse(BaseModel):
    detail: str

