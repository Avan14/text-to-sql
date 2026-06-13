"""
app/generation/generator.py

LLM wrapper for SQL generation.
Handles: API call, markdown fence stripping, CANNOT_ANSWER detection.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from openai import OpenAI

from app.core.config import get_settings
from app.core.logging import get_logger
from app.generation.prompts import build_initial_messages

logger = get_logger(__name__)

# Regex to strip ```sql ... ``` or ``` ... ``` fences from LLM output
_FENCE_RE = re.compile(r"^```(?:sql)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


@dataclass
class GenerationResult:
    sql: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cannot_answer: bool = False


def _strip_fences(text: str) -> str:
    """Remove markdown code fences from LLM output."""
    text = text.strip()
    match = _FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text


def _get_client() -> OpenAI:
    settings = get_settings()
    return OpenAI(api_key=settings.openai_api_key)


def generate_sql(
    question: str,
    schema: str,
    messages: list[dict] | None = None,
    prompt_version: int = 2,
) -> GenerationResult:
    """
    Generate SQL from a natural language question.

    Args:
        question: The natural language question.
        schema: Formatted schema string (full DDL or retrieved context).
        messages: Pre-built messages list (used by correction loop). If None,
                  build from question + schema.
        prompt_version: Which prompt template to use (1 or 2).

    Returns:
        GenerationResult with the cleaned SQL and token/latency metadata.
    """
    settings = get_settings()
    client = _get_client()

    if messages is None:
        messages = build_initial_messages(question, schema, version=prompt_version)

    start = time.perf_counter()
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=messages,
        temperature=0.0,          # deterministic — SQL should not be creative
        max_tokens=512,
        timeout=30,
    )
    latency_ms = (time.perf_counter() - start) * 1000

    raw = response.choices[0].message.content or ""
    sql = _strip_fences(raw)

    cannot_answer = sql.strip().upper().startswith("CANNOT_ANSWER")

    usage = response.usage
    result = GenerationResult(
        sql=sql,
        prompt_tokens=usage.prompt_tokens if usage else 0,
        completion_tokens=usage.completion_tokens if usage else 0,
        latency_ms=latency_ms,
        cannot_answer=cannot_answer,
    )

    logger.info(
        "Generated SQL | model=%s latency=%.0fms tokens=%d+%d cannot_answer=%s",
        settings.llm_model,
        latency_ms,
        result.prompt_tokens,
        result.completion_tokens,
        cannot_answer,
    )
    return result
