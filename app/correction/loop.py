"""
app/correction/loop.py

Self-correction retry loop.
  1. Generate SQL from question + schema context.
  2. Validate safety + syntax.
  3. Try execution.
  4. On error, build correction prompt and retry (up to max_retries).
  5. Log each attempt for observability.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from app.core.config import get_settings
from app.core.database import QueryResult, try_execute
from app.core.logging import get_logger
from app.generation.generator import GenerationResult, generate_sql
from app.generation.prompts import build_correction_messages, build_initial_messages
from app.generation.validator import validate_sql

logger = get_logger(__name__)


class MaxRetriesExceeded(Exception):
    """Raised when all retry attempts are exhausted."""
    def __init__(self, last_sql: str, last_error: str, attempts: int):
        self.last_sql = last_sql
        self.last_error = last_error
        self.attempts = attempts
        super().__init__(
            f"Failed after {attempts} attempts. Last error: {last_error}"
        )


@dataclass
class AttemptLog:
    attempt: int
    sql: str
    error_type: str       # "safety" | "syntax" | "execution" | ""
    error_message: str
    success: bool
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


@dataclass
class CorrectionResult:
    sql: str
    query_result: QueryResult
    attempts: int
    total_latency_ms: float
    attempt_logs: list[AttemptLog] = field(default_factory=list)
    from_cache: bool = False


def run_correction_loop(
    question: str,
    schema: str,
    max_retries: int | None = None,
    prompt_version: int = 2,
) -> CorrectionResult:
    """
    Generate SQL and self-correct until success or max_retries.

    Args:
        question: Natural language question.
        schema: Formatted schema string (full DDL or retrieved context).
        max_retries: Override default from settings.
        prompt_version: Prompt template version to use.

    Returns:
        CorrectionResult with final SQL, query result, and per-attempt logs.

    Raises:
        MaxRetriesExceeded: When all attempts fail.
    """
    settings = get_settings()
    max_retries = max_retries or settings.max_retries

    loop_start = time.perf_counter()
    attempt_logs: list[AttemptLog] = []

    # Initial messages
    messages = build_initial_messages(question, schema, version=prompt_version)
    last_sql = ""
    last_error = ""

    for attempt in range(1, max_retries + 1):
        logger.info("Correction loop attempt %d/%d", attempt, max_retries)

        # ── Step 1: Generate ─────────────────────────────────────────────────
        gen: GenerationResult = generate_sql(
            question=question,
            schema=schema,
            messages=messages,
            prompt_version=prompt_version,
        )
        last_sql = gen.sql

        if gen.cannot_answer:
            raise MaxRetriesExceeded(
                last_sql=last_sql,
                last_error="LLM responded CANNOT_ANSWER — question may be out of schema scope.",
                attempts=attempt,
            )

        # ── Step 2: Validate ─────────────────────────────────────────────────
        validation = validate_sql(gen.sql)
        if not validation.is_valid:
            last_error = validation.error
            attempt_logs.append(AttemptLog(
                attempt=attempt,
                sql=gen.sql,
                error_type=validation.error_type,
                error_message=last_error,
                success=False,
                latency_ms=gen.latency_ms,
                prompt_tokens=gen.prompt_tokens,
                completion_tokens=gen.completion_tokens,
            ))
            logger.warning(
                "Attempt %d validation failed (%s): %s",
                attempt, validation.error_type, last_error,
            )
            # Build correction prompt for next iteration
            messages = build_correction_messages(
                question=question,
                bad_sql=gen.sql,
                error=last_error,
                schema=schema,
                attempt=attempt,
                max_retries=max_retries,
            )
            continue

        # ── Step 3: Execute ──────────────────────────────────────────────────
        query_result, exec_error = try_execute(gen.sql)
        if exec_error:
            last_error = exec_error
            attempt_logs.append(AttemptLog(
                attempt=attempt,
                sql=gen.sql,
                error_type="execution",
                error_message=last_error,
                success=False,
                latency_ms=gen.latency_ms,
                prompt_tokens=gen.prompt_tokens,
                completion_tokens=gen.completion_tokens,
            ))
            logger.warning("Attempt %d execution failed: %s", attempt, last_error)
            messages = build_correction_messages(
                question=question,
                bad_sql=gen.sql,
                error=last_error,
                schema=schema,
                attempt=attempt,
                max_retries=max_retries,
            )
            continue

        # ── Success ──────────────────────────────────────────────────────────
        total_latency_ms = (time.perf_counter() - loop_start) * 1000
        attempt_logs.append(AttemptLog(
            attempt=attempt,
            sql=gen.sql,
            error_type="",
            error_message="",
            success=True,
            latency_ms=gen.latency_ms,
            prompt_tokens=gen.prompt_tokens,
            completion_tokens=gen.completion_tokens,
        ))
        logger.info(
            "Success on attempt %d | %.0fms total | %d rows",
            attempt, total_latency_ms, query_result.row_count,
        )
        return CorrectionResult(
            sql=gen.sql,
            query_result=query_result,
            attempts=attempt,
            total_latency_ms=total_latency_ms,
            attempt_logs=attempt_logs,
        )

    # All attempts exhausted
    raise MaxRetriesExceeded(
        last_sql=last_sql,
        last_error=last_error,
        attempts=max_retries,
    )
