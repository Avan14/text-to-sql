"""
app/schema/retriever.py

At query time: embed the question → cosine similarity against FAISS index
→ return top-k tables + FK-adjacent tables (coverage guard).
Falls back to full schema if confidence is too low.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from app.core.config import get_settings
from app.core.logging import get_logger
from app.schema.embedder import embed_texts, index_exists, load_index, build_schema_index
from app.schema.extractor import TableMetadata, extract_all_tables

logger = get_logger(__name__)

# Minimum cosine similarity score to trust retrieval; below this → full schema fallback
_CONFIDENCE_THRESHOLD = 0.25


@lru_cache(maxsize=1)
def _get_index_and_tables() -> tuple:
    """Load (or build) the FAISS index once and cache in memory."""
    if index_exists():
        return load_index()

    logger.warning(
        "Schema index not found on disk — building in-memory index now. "
        "Run `python -m app.schema.embedder` to persist it."
    )
    tables = extract_all_tables()
    index, tables = build_schema_index(tables)
    return index, tables


def _expand_with_fk_neighbours(
    selected: list[TableMetadata],
    all_tables: list[TableMetadata],
) -> list[TableMetadata]:
    """
    Add any tables directly reachable via FK from the selected set.
    Prevents missing the 'other side' of a join.

    Example: selected = [invoices] → also include invoice_items (FK child).
    """
    selected_names = {t.name for t in selected}
    table_by_name = {t.name: t for t in all_tables}

    extras: list[TableMetadata] = []
    for table in selected:
        for related_name in table.related_tables:
            if related_name not in selected_names:
                neighbour = table_by_name.get(related_name)
                if neighbour:
                    extras.append(neighbour)
                    selected_names.add(related_name)
                    logger.debug(
                        "FK expansion: added '%s' (referenced by '%s')",
                        related_name, table.name,
                    )

    return selected + extras


def retrieve_relevant_tables(
    question: str,
    top_k: int | None = None,
) -> list[TableMetadata]:
    """
    Retrieve the most semantically relevant tables for a question.

    Pipeline:
      1. Embed the question.
      2. Cosine similarity search in FAISS (inner-product on L2-normalised vectors).
      3. If best score < threshold → full schema fallback.
      4. FK-expand: include directly related tables not in top-k.

    Args:
        question: Natural language question.
        top_k: Number of tables to retrieve. Defaults to settings.schema_top_k.

    Returns:
        Ordered list of TableMetadata (most relevant first).
    """
    try:
        import faiss
    except ImportError as exc:
        raise ImportError("faiss-cpu required for schema retrieval") from exc

    settings = get_settings()
    top_k = top_k or settings.schema_top_k

    index, all_tables = _get_index_and_tables()

    # Embed question
    q_vec = embed_texts([question])           # shape (1, dim)
    faiss.normalize_L2(q_vec)

    # Search
    n_results = min(top_k, index.ntotal)
    scores, indices = index.search(q_vec, n_results)   # shapes (1, k)
    scores = scores[0]
    indices = indices[0]

    # Confidence check
    best_score = float(scores[0]) if len(scores) > 0 else 0.0
    if best_score < _CONFIDENCE_THRESHOLD:
        logger.warning(
            "Low retrieval confidence (%.3f < %.3f) — falling back to full schema",
            best_score, _CONFIDENCE_THRESHOLD,
        )
        return all_tables

    selected = [all_tables[i] for i in indices if i >= 0]

    logger.info(
        "Retrieved %d tables for question | top score=%.3f | tables=%s",
        len(selected),
        best_score,
        [t.name for t in selected],
    )

    # FK expansion
    expanded = _expand_with_fk_neighbours(selected, all_tables)

    if len(expanded) > len(selected):
        logger.info(
            "FK expansion added %d table(s): %s",
            len(expanded) - len(selected),
            [t.name for t in expanded[len(selected):]],
        )

    return expanded


def format_schema_context(tables: list[TableMetadata]) -> str:
    """
    Format a list of TableMetadata into a prompt-ready schema string.
    """
    return "\n\n".join(t.to_prompt_text() for t in tables)


def get_schema_context(question: str, top_k: int | None = None) -> str:
    """
    High-level helper: retrieve relevant tables and format as prompt context.
    Single call used by the API and correction loop.
    """
    tables = retrieve_relevant_tables(question, top_k=top_k)
    return format_schema_context(tables)


def invalidate_cache() -> None:
    """Force reload of the index (call after schema changes)."""
    _get_index_and_tables.cache_clear()
    logger.info("Schema index cache cleared")
