"""
app/api/routes/query.py
POST /query — the core endpoint.
"""
from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException

from app.api.cache import get_cache
from app.api.models import (
    AttemptDetail,
    ErrorResponse,
    QueryRequest,
    QueryResponse,
)
from app.correction.loop import MaxRetriesExceeded, run_correction_loop
from app.core.logging import get_logger
from app.monitoring.mlflow_tracker import log_query
from app.schema.retriever import get_schema_context

router = APIRouter()
logger = get_logger(__name__)


@router.post(
    "/query",
    response_model=QueryResponse,
    responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    summary="Convert a natural language question to SQL and execute it",
)
def query(request: QueryRequest) -> QueryResponse:
    request_start = time.perf_counter()

    # ── 1. Cache check ────────────────────────────────────────────────────────
    cache = get_cache()
    cached = cache.get(request.question)
    if cached:
        cached["from_cache"] = True
        return QueryResponse(**cached)

    # ── 2. Retrieve relevant schema context ───────────────────────────────────
    try:
        schema_context = get_schema_context(request.question, top_k=request.top_k)
    except Exception as exc:
        logger.error("Schema retrieval failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Schema retrieval failed: {exc}")

    # ── 3. Generate + self-correct ────────────────────────────────────────────
    try:
        result = run_correction_loop(
            question=request.question,
            schema=schema_context,
            max_retries=request.max_retries,
        )
    except MaxRetriesExceeded as exc:
        total_ms = (time.perf_counter() - request_start) * 1000
        log_query(
            question=request.question,
            sql=exc.last_sql,
            attempts=exc.attempts,
            success=False,
            latency_ms=total_ms,
            error=str(exc),
        )
        raise HTTPException(
            status_code=422,
            detail={
                "error": "Failed to generate valid SQL after maximum retries.",
                "last_sql": exc.last_sql,
                "attempts": exc.attempts,
                "detail": exc.last_error,
            },
        )
    except Exception as exc:
        logger.error("Unexpected error during generation: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))

    # ── 4. Build response ─────────────────────────────────────────────────────
    attempt_details = [
        AttemptDetail(**vars(a)) for a in result.attempt_logs
    ]

    response = QueryResponse(
        question=request.question,
        sql=result.sql,
        columns=result.query_result.columns,
        rows=[list(row) for row in result.query_result.rows],
        row_count=result.query_result.row_count,
        attempts=result.attempts,
        total_latency_ms=result.total_latency_ms,
        from_cache=False,
        attempt_details=attempt_details,
    )

    # ── 5. Log to MLflow ──────────────────────────────────────────────────────
    log_query(
        question=request.question,
        sql=result.sql,
        attempts=result.attempts,
        success=True,
        latency_ms=result.total_latency_ms,
    )

    # ── 6. Store in cache ──────────────────────────────────────────────────────
    cache.set(request.question, response.model_dump())

    return response
