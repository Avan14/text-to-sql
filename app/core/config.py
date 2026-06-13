"""
app/core/config.py
Centralised Pydantic-Settings configuration loaded from .env
"""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM ───────────────────────────────────────────────────────────────────
    openai_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # ── Database ───────────────────────────────────────────────────────────────
    database_url: str = "sqlite:///./data/chinook.db"

    # ── Application ────────────────────────────────────────────────────────────
    log_level: str = "INFO"
    max_retries: int = 3
    schema_top_k: int = 5
    cache_ttl_seconds: int = 3600

    # ── Redis ──────────────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    use_redis_cache: bool = False

    # ── MLflow ─────────────────────────────────────────────────────────────────
    mlflow_tracking_uri: str = "http://localhost:5001"
    mlflow_experiment_name: str = "text-to-sql"

    # ── Langfuse ───────────────────────────────────────────────────────────────
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    # ── FastAPI ────────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # ── Streamlit ──────────────────────────────────────────────────────────────
    api_base_url: str = "http://localhost:8000"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
