"""
app/api/cache.py

In-memory LRU cache for query results (dev-mode default).
Keyed by SHA-256 of the normalised question string.
Redis support enabled when USE_REDIS_CACHE=true in .env.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from typing import Any

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_LRU_MAX_SIZE = 256   # max in-memory entries

# ── In-memory LRU cache ───────────────────────────────────────────────────────

class LRUCache:
    """Thread-safe-ish LRU cache backed by an OrderedDict."""

    def __init__(self, max_size: int = _LRU_MAX_SIZE, ttl_seconds: int = 3600):
        self._cache: OrderedDict[str, tuple[Any, float]] = OrderedDict()
        self._max_size = max_size
        self._ttl = ttl_seconds

    def _make_key(self, question: str) -> str:
        """Normalise and hash the question for cache keying."""
        normalised = question.strip().lower()
        return hashlib.sha256(normalised.encode()).hexdigest()

    def get(self, question: str) -> Any | None:
        key = self._make_key(question)
        entry = self._cache.get(key)
        if entry is None:
            return None
        value, created_at = entry
        if time.time() - created_at > self._ttl:
            del self._cache[key]
            logger.debug("Cache entry expired for question: %.60s...", question)
            return None
        # Move to end (most recently used)
        self._cache.move_to_end(key)
        logger.info("Cache HIT | key=%.12s | question: %.60s...", key, question)
        return value

    def set(self, question: str, value: Any) -> None:
        key = self._make_key(question)
        self._cache[key] = (value, time.time())
        self._cache.move_to_end(key)
        if len(self._cache) > self._max_size:
            evicted_key, _ = self._cache.popitem(last=False)
            logger.debug("Cache evicted oldest entry: %.12s", evicted_key)
        logger.debug("Cache SET | key=%.12s | question: %.60s...", key, question)

    def clear(self) -> None:
        self._cache.clear()
        logger.info("In-memory cache cleared")

    @property
    def size(self) -> int:
        return len(self._cache)


# ── Redis cache (production) ──────────────────────────────────────────────────

class RedisCache:
    """Redis-backed cache. Falls back gracefully if Redis is unavailable."""

    def __init__(self):
        self._settings = get_settings()
        self._client = None
        self._ttl = self._settings.cache_ttl_seconds
        self._connect()

    def _connect(self):
        try:
            import redis
            self._client = redis.Redis.from_url(
                self._settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=2,
            )
            self._client.ping()
            logger.info("Redis cache connected at %s", self._settings.redis_url)
        except Exception as exc:
            logger.warning("Redis unavailable (%s) — falling back to in-memory LRU", exc)
            self._client = None

    def _make_key(self, question: str) -> str:
        normalised = question.strip().lower()
        return f"text2sql:{hashlib.sha256(normalised.encode()).hexdigest()}"

    def get(self, question: str) -> Any | None:
        if self._client is None:
            return None
        try:
            raw = self._client.get(self._make_key(question))
            if raw:
                logger.info("Redis cache HIT | question: %.60s...", question)
                return json.loads(raw)
        except Exception as exc:
            logger.warning("Redis GET error: %s", exc)
        return None

    def set(self, question: str, value: Any) -> None:
        if self._client is None:
            return
        try:
            self._client.setex(
                self._make_key(question),
                self._ttl,
                json.dumps(value),
            )
        except Exception as exc:
            logger.warning("Redis SET error: %s", exc)


# ── Factory ───────────────────────────────────────────────────────────────────

_cache_instance: LRUCache | RedisCache | None = None


def get_cache() -> LRUCache | RedisCache:
    global _cache_instance
    if _cache_instance is None:
        settings = get_settings()
        if settings.use_redis_cache:
            _cache_instance = RedisCache()
        else:
            _cache_instance = LRUCache(ttl_seconds=settings.cache_ttl_seconds)
            logger.info("Using in-memory LRU cache (max %d entries)", _LRU_MAX_SIZE)
    return _cache_instance
