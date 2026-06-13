"""
app/schema/embedder.py

Embeds table metadata into a FAISS vector index.
Index is persisted to disk so startup skips re-embedding unless schema changes.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from app.core.logging import get_logger
from app.schema.extractor import TableMetadata

logger = get_logger(__name__)

# Paths for persisted index artifacts
_INDEX_PATH = Path("data/schema_index.faiss")
_META_PATH = Path("data/schema_index_meta.pkl")


def _get_openai_client():
    from openai import OpenAI
    return OpenAI(api_key=get_settings().openai_api_key)


def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Embed a list of strings using OpenAI embeddings.
    Returns shape (N, embedding_dim) float32 array.
    """
    settings = get_settings()
    client = _get_openai_client()

    response = client.embeddings.create(
        model=settings.embedding_model,
        input=texts,
    )
    vectors = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
    arr = np.array(vectors, dtype=np.float32)
    logger.info(
        "Embedded %d texts → shape %s using %s",
        len(texts), arr.shape, settings.embedding_model,
    )
    return arr


def build_schema_index(tables: list[TableMetadata]) -> tuple:
    """
    Embed all tables and build a FAISS flat L2 index.

    Returns:
        (index, tables) tuple — the FAISS index and the ordered table list
        (order matters: index position i corresponds to tables[i]).
    """
    try:
        import faiss
    except ImportError as exc:
        raise ImportError(
            "faiss-cpu is required for schema embeddings. "
            "Install with: pip install faiss-cpu"
        ) from exc

    texts = [t.to_embed_text() for t in tables]
    vectors = embed_texts(texts)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)   # Inner-product (cosine after normalising)
    faiss.normalize_L2(vectors)
    index.add(vectors)

    logger.info("Built FAISS index with %d vectors (dim=%d)", index.ntotal, dim)
    return index, tables


def save_index(index, tables: list[TableMetadata]) -> None:
    """Persist FAISS index and table metadata to disk."""
    try:
        import faiss
    except ImportError as exc:
        raise ImportError("faiss-cpu required") from exc

    _INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(_INDEX_PATH))
    with open(_META_PATH, "wb") as f:
        pickle.dump(tables, f)
    logger.info("Saved FAISS index to %s", _INDEX_PATH)


def load_index() -> tuple:
    """
    Load persisted FAISS index and table metadata from disk.

    Returns:
        (index, tables) tuple.

    Raises:
        FileNotFoundError: If the index hasn't been built yet.
    """
    try:
        import faiss
    except ImportError as exc:
        raise ImportError("faiss-cpu required") from exc

    if not _INDEX_PATH.exists() or not _META_PATH.exists():
        raise FileNotFoundError(
            f"Schema index not found at {_INDEX_PATH}. "
            "Run `python -m app.schema.embedder` to build it."
        )

    index = faiss.read_index(str(_INDEX_PATH))
    with open(_META_PATH, "rb") as f:
        tables: list[TableMetadata] = pickle.load(f)

    logger.info("Loaded FAISS index (%d vectors) from %s", index.ntotal, _INDEX_PATH)
    return index, tables


def index_exists() -> bool:
    return _INDEX_PATH.exists() and _META_PATH.exists()


# ── CLI entrypoint: python -m app.schema.embedder ─────────────────────────────
if __name__ == "__main__":
    from app.schema.extractor import extract_all_tables, save_metadata

    print("Extracting schema metadata from database...")
    tables = extract_all_tables()
    save_metadata(tables)

    print(f"Building embeddings for {len(tables)} tables...")
    index, tables = build_schema_index(tables)
    save_index(index, tables)
    print("✅ Schema index built and saved.")
