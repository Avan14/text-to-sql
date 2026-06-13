"""
app/api/models.py
Pydantic request / response models for the FastAPI layer.
"""
from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000,
                          description="Natural language question about the database")
    top_k: int = Field(default=5, ge=1, le=20,
                       description="Number of schema tables to retrieve (Phase 2)")
    max_retries: int = Field(default=3, ge=1, le=5,
                             description="Maximum self-correction attempts")


class AttemptDetail(BaseModel):
    attempt: int
    sql: str
    error_type: str        # "safety" | "syntax" | "execution" | ""
    error_message: str
    success: bool
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


class QueryResponse(BaseModel):
    question: str
    sql: str
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    attempts: int
    total_latency_ms: float
    from_cache: bool = False
    attempt_details: list[AttemptDetail] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error: str
    detail: str = ""
    last_sql: str = ""
    attempts: int = 0


class HealthResponse(BaseModel):
    status: str = "ok"
    database: str = "connected"
    schema_index: str = "loaded"
