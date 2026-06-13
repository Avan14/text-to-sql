"""
app/generation/validator.py

Two-stage SQL validation:
  Stage 1 — Safety AST parse: block forbidden statement types before anything hits the DB.
  Stage 2 — Syntax check: catch malformed SQL before a DB round-trip.
"""
from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import ErrorLevel
from sqlglot.errors import SqlglotError

from app.core.logging import get_logger

logger = get_logger(__name__)

# Statement types that must never reach the database
FORBIDDEN_KEYS = frozenset({
    "drop", "delete", "update", "insert", "truncate",
    "alter", "create", "merge", "replace", "exec",
    "execute", "call", "grant", "revoke",
})


class SQLSafetyError(ValueError):
    """Raised when SQL contains a forbidden statement type."""


class SQLSyntaxError(ValueError):
    """Raised when SQL is syntactically invalid."""


@dataclass
class ValidationResult:
    is_valid: bool
    error: str = ""
    error_type: str = ""   # "safety" | "syntax" | ""


def validate_sql(sql: str, dialect: str = "sqlite") -> ValidationResult:
    """
    Validate SQL safety and syntax.

    Args:
        sql: The SQL string to validate.
        dialect: Database dialect for dialect-aware parsing.

    Returns:
        ValidationResult — callers should check .is_valid before executing.

    Raises:
        SQLSafetyError: If a forbidden statement type is detected.
        SQLSyntaxError: If the SQL is syntactically invalid.
    """
    sql = sql.strip()

    # ── Stage 1: Safety check ──────────────────────────────────────────────────
    try:
        statements = sqlglot.parse(sql, dialect=dialect)
    except SqlglotError as exc:
        # If sqlglot can't parse it at all, treat as syntax error
        msg = f"SQL parsing failed: {exc}"
        logger.warning("Syntax error during safety check: %s", msg)
        return ValidationResult(is_valid=False, error=msg, error_type="syntax")

    if not statements:
        return ValidationResult(
            is_valid=False,
            error="Empty SQL statement.",
            error_type="syntax",
        )

    for stmt in statements:
        if stmt is None:
            continue
        stmt_key = stmt.key.lower()
        if stmt_key in FORBIDDEN_KEYS:
            msg = f"Forbidden SQL statement type: '{stmt_key.upper()}'. Only SELECT is allowed."
            logger.error("Safety violation: %s | SQL: %.200s", msg, sql)
            return ValidationResult(is_valid=False, error=msg, error_type="safety")

    # ── Stage 2: Strict syntax check ──────────────────────────────────────────
    try:
        sqlglot.parse(sql, dialect=dialect, error_level=ErrorLevel.RAISE)
    except SqlglotError as exc:
        msg = f"SQL syntax error: {exc}"
        logger.warning("Syntax error: %s | SQL: %.200s", msg, sql)
        return ValidationResult(is_valid=False, error=msg, error_type="syntax")

    logger.debug("SQL passed validation | %.200s", sql)
    return ValidationResult(is_valid=True)
