"""
app/core/database.py
SQLAlchemy engine factory, schema DDL extractor, and safe query executor.
"""
from __future__ import annotations

import textwrap
from typing import Any

from sqlalchemy import create_engine, inspect, text, MetaData
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def _make_engine():
    settings = get_settings()
    url = settings.database_url
    # connect_args only needed for SQLite to allow multi-thread access
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, echo=False)


# Module-level engine singleton
_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = _make_engine()
    return _engine


# ─── Schema Extraction ────────────────────────────────────────────────────────

def get_schema_ddl() -> str:
    """
    Reflect all tables from the connected database and return a compact DDL
    string suitable for injecting into an LLM prompt.

    Returns a string like:
        Table: artists
        Columns: ArtistId (INTEGER, PK), Name (NVARCHAR)

        Table: albums
        Columns: AlbumId (INTEGER, PK), Title (NVARCHAR), ArtistId (INTEGER, FK→artists.ArtistId)
        ...
    """
    engine = get_engine()
    inspector = inspect(engine)
    table_names = inspector.get_table_names()

    lines: list[str] = []
    for table in table_names:
        columns = inspector.get_columns(table)
        pk_cols = {c["name"] for c in inspector.get_pk_constraint(table).get("constrained_columns", [])}
        fk_map: dict[str, str] = {}
        for fk in inspector.get_foreign_keys(table):
            for col, ref_col in zip(fk["constrained_columns"], fk["referred_columns"]):
                fk_map[col] = f"FK→{fk['referred_table']}.{ref_col}"

        col_parts: list[str] = []
        for col in columns:
            col_name = col["name"]
            col_type = str(col["type"])
            tags: list[str] = []
            if col_name in pk_cols:
                tags.append("PK")
            if col_name in fk_map:
                tags.append(fk_map[col_name])
            suffix = f" ({', '.join(tags)})" if tags else ""
            col_parts.append(f"{col_name} {col_type}{suffix}")

        lines.append(f"Table: {table}")
        lines.append(f"Columns: {', '.join(col_parts)}")
        lines.append("")

    ddl = "\n".join(lines).strip()
    logger.info("Extracted DDL for %d tables", len(table_names))
    return ddl


def get_table_names() -> list[str]:
    """Return all table names in the connected database."""
    inspector = inspect(get_engine())
    return inspector.get_table_names()


def get_foreign_keys() -> dict[str, list[dict]]:
    """
    Return a mapping of table_name → list of FK dicts.
    Each FK dict: {from_col, to_table, to_col}
    """
    inspector = inspect(get_engine())
    result: dict[str, list[dict]] = {}
    for table in inspector.get_table_names():
        fks = []
        for fk in inspector.get_foreign_keys(table):
            for from_col, to_col in zip(fk["constrained_columns"], fk["referred_columns"]):
                fks.append({
                    "from_col": from_col,
                    "to_table": fk["referred_table"],
                    "to_col": to_col,
                })
        result[table] = fks
    return result


# ─── Query Execution ──────────────────────────────────────────────────────────

class QueryResult:
    """Holds the result of a successfully executed SQL query."""
    def __init__(self, columns: list[str], rows: list[tuple[Any, ...]]):
        self.columns = columns
        self.rows = rows
        self.row_count = len(rows)

    def to_dict_list(self) -> list[dict[str, Any]]:
        return [dict(zip(self.columns, row)) for row in self.rows]


def execute_query(sql: str, max_rows: int = 500) -> QueryResult:
    """
    Execute a SELECT query against the database.

    Args:
        sql: The SQL string to execute (must be a SELECT).
        max_rows: Cap result set to avoid memory issues.

    Returns:
        QueryResult with columns and rows.

    Raises:
        SQLAlchemyError: On execution failure (caller handles retry logic).
    """
    engine = get_engine()
    with engine.connect() as conn:
        result = conn.execute(text(sql))
        columns = list(result.keys())
        rows = result.fetchmany(max_rows)
        logger.debug("Query returned %d rows (capped at %d)", len(rows), max_rows)
        return QueryResult(columns=columns, rows=rows)


def try_execute(sql: str, max_rows: int = 500) -> tuple[QueryResult | None, str | None]:
    """
    Attempt to execute SQL.

    Returns:
        (QueryResult, None) on success
        (None, error_message) on failure
    """
    try:
        result = execute_query(sql, max_rows=max_rows)
        return result, None
    except SQLAlchemyError as exc:
        error_msg = textwrap.shorten(str(exc), width=500, placeholder="...")
        logger.warning("Query execution failed: %s", error_msg)
        return None, error_msg
