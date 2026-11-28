"""Redis-backed storage shared by the Chapter 7 services."""

from __future__ import annotations

import os

import redis


def create_redis_client() -> redis.Redis:
    """Create a Redis client using REDIS_URL or the local Redis default."""
    return redis.Redis.from_url(
        os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
    )


redis_client = create_redis_client()


def cache_key(kind: str, key: str) -> str:
    """Namespace cache entries to avoid collisions with other applications."""
    return f"chapter7:{kind}:{key}"
