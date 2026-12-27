from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class SourceChunk(BaseModel):
    id: int
    doc: str
    heading: str = ""
    text: str
    score: float


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    verify: Optional[bool] = None


class AskResponse(BaseModel):
    request_id: Optional[int] = None
    question: str
    answer: Optional[str] = None
    verified_answer: Optional[str] = None
    source: Optional[int] = None
    verdict: str = ""
    sources: List[SourceChunk] = Field(default_factory=list)
    raw: str = ""
    verified_raw: str = ""
    guard_triggered: bool = False
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    llm_model: str = ""


class FeedbackRequest(BaseModel):
    request_id: int
    rating: int = Field(ge=-1, le=1)
    comment: str = Field(default="", max_length=2000)


class FeedbackResponse(BaseModel):
    id: int
    status: str = "ok"


class MetricsResponse(BaseModel):
    total_requests: int
    avg_latency_ms: float
    p95_latency_ms: float
    refusal_rate: float
    total_prompt_tokens: int
    total_output_tokens: int
    avg_prompt_tokens: float
    avg_output_tokens: float
    verified_share: float


class HealthResponse(BaseModel):
    status: str
    llm_model: str
    embedding_model: str
    chunks: int
    verifier_enabled: bool
    llm_backend: str = "llama_server"
    top_k: int = 5
    max_new_tokens: int = 64
    guard_enabled: bool = True
