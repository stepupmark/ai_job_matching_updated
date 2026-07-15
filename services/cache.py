"""
Redis cache wrapper.
• get/set for match results (keyed by JD hash + top_n)
• Graceful degradation: if Redis is unavailable, cache ops are no-ops.
"""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Optional

import redis.asyncio as aioredis

from resume_matcher.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

_pool: aioredis.Redis | None = None


async def get_cache() -> aioredis.Redis | None:
    global _pool
    if _pool is None:
        try:
            _pool = aioredis.from_url(
                settings.redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=2,
            )
            await _pool.ping()
            logger.info("Redis connected: %s", settings.redis_url)
        except Exception as e:
            logger.warning("Redis unavailable (%s). Caching disabled.", e)
            _pool = None
    return _pool


def match_cache_key(jd_text: str, top_n: int) -> str:
    h = hashlib.md5(jd_text.encode()).hexdigest()
    return f"match:{h}:{top_n}"


async def get_cached_match(jd_text: str, top_n: int) -> Optional[dict]:
    cache = await get_cache()
    if cache is None:
        return None
    try:
        raw = await cache.get(match_cache_key(jd_text, top_n))
        return json.loads(raw) if raw else None
    except Exception as e:
        logger.warning("Cache read error: %s", e)
        return None


async def set_cached_match(jd_text: str, top_n: int, result: dict) -> None:
    cache = await get_cache()
    if cache is None:
        return
    try:
        await cache.setex(
            match_cache_key(jd_text, top_n),
            settings.cache_ttl_seconds,
            json.dumps(result),
        )
    except Exception as e:
        logger.warning("Cache write error: %s", e)


async def clear_match_cache() -> None:
    cache = await get_cache()
    if cache is None:
        return
    try:
        keys = await cache.keys("match:*")
        if keys:
            await cache.delete(*keys)
            logger.info("Cleared %d cached match results from Redis", len(keys))
    except Exception as e:
        logger.warning("Failed to clear match cache: %s", e)
