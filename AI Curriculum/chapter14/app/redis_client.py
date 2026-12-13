from __future__ import annotations

import os
import json
from typing import Any

from redis.asyncio import Redis


class QueueFullError(RuntimeError):
    pass


class RedisClient:
    """Shared asynchronous Redis client for the API and worker."""

    def __init__(self, redis_url: str | None = None) -> None:
        self.redis_url = redis_url or os.getenv(
            "REDIS_URL",
            "redis://localhost:6379/0",
        )
        self.client = Redis.from_url(
            self.redis_url,
            decode_responses=True,
        )

    async def ping(self) -> bool:
        """Return True when Redis is reachable."""
        return bool(await self.client.ping())

    async def enqueue(
        self,
        queue_name: str,
        payload: dict[str, Any],
        *,
        max_size: int | None = None,
    ) -> int:
        """Append a JSON job to a FIFO Redis list.

        RPUSH adds jobs to the right side and ``blpop`` removes them from
        the left side, so the oldest job is consumed first.
        """
        if max_size is not None:
            if max_size < 1:
                raise ValueError("max_size must be greater than zero")
            current_size = await self.client.llen(queue_name)
            if current_size >= max_size:
                raise QueueFullError(f"Queue '{queue_name}' is full")

        return await self.client.rpush(queue_name, json.dumps(payload))

    async def dequeue(
        self,
        queue_name: str,
        *,
        timeout: int = 0,
    ) -> dict[str, Any] | None:
        """Remove and return the oldest job, waiting up to ``timeout`` seconds."""
        if timeout < 0:
            raise ValueError("timeout cannot be negative")

        item = await self.client.blpop(queue_name, timeout=timeout)
        if item is None:
            return None

        _, raw_payload = item
        return json.loads(raw_payload)

    async def close(self) -> None:
        """Close the underlying Redis connection pool."""
        await self.client.aclose()


redis_client = RedisClient()
