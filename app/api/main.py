"""
app/api/main.py
FastAPI application entry point.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.query import router as query_router
from app.api.models import HealthResponse
from app.core.config import get_settings
from app.core.database import get_engine, get_table_names
from app.core.logging import get_logger
from app.schema.retriever import _get_index_and_tables, invalidate_cache

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up DB connection and schema index on startup."""
    settings = get_settings()
    logger.info("Starting Text-to-SQL API | model=%s", settings.llm_model)

    # Validate DB connection
    try:
        tables = get_table_names()
        logger.info("Database connected — %d tables found", len(tables))
    except Exception as exc:
        logger.error("Database connection failed: %s", exc)
        raise

    # Pre-load schema index into memory (avoids cold-start latency on first request)
    if settings.openai_api_key:
        try:
            _get_index_and_tables()
            logger.info("Schema index loaded into memory")
        except Exception as exc:
            logger.warning("Schema index warm-up failed (will retry on first request): %s", exc)
    else:
        logger.warning("OPENAI_API_KEY not set — schema index will not be loaded")

    yield

    logger.info("Shutting down Text-to-SQL API")
    invalidate_cache()


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="Text-to-SQL API",
        description=(
            "Production-grade natural language to SQL pipeline with "
            "schema intelligence, self-correction, and MLOps observability."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS — allow Streamlit (localhost:8501) to call the API
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Routes
    app.include_router(query_router, prefix="", tags=["Query"])

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    def health():
        """Health check — verifies DB connection and schema index status."""
        try:
            get_table_names()
            db_status = "connected"
        except Exception:
            db_status = "error"

        from app.schema.embedder import index_exists
        index_status = "loaded" if index_exists() else "not built"

        return HealthResponse(
            status="ok" if db_status == "connected" else "degraded",
            database=db_status,
            schema_index=index_status,
        )

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    uvicorn.run(
        "app.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        log_level=settings.log_level.lower(),
    )
