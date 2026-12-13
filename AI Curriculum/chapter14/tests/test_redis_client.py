import asyncio

import pytest

from app.redis_client import QueueFullError, RedisClient


class FakeRedis:
    def __init__(self):
        self.items = {}

    async def llen(self, key):
        return len(self.items.get(key, []))

    async def rpush(self, key, value):
        self.items.setdefault(key, []).append(value)
        return len(self.items[key])

    async def blpop(self, key, timeout=0):
        values = self.items.get(key, [])
        if not values:
            return None
        return key, values.pop(0)


def test_enqueue_and_dequeue_are_fifo():
    async def scenario():
        client = RedisClient(redis_url="redis://unused")
        client.client = FakeRedis()

        await client.enqueue("jobs", {"job_id": "job-1"})
        await client.enqueue("jobs", {"job_id": "job-2"})

        assert await client.dequeue("jobs") == {"job_id": "job-1"}
        assert await client.dequeue("jobs") == {"job_id": "job-2"}

    asyncio.run(scenario())


def test_enqueue_rejects_full_queue():
    async def scenario():
        client = RedisClient(redis_url="redis://unused")
        client.client = FakeRedis()
        await client.enqueue("jobs", {"job_id": "job-1"})

        with pytest.raises(QueueFullError):
            await client.enqueue("jobs", {"job_id": "job-2"}, max_size=1)

    asyncio.run(scenario())


def test_dequeue_returns_none_for_empty_queue():
    async def scenario():
        client = RedisClient(redis_url="redis://unused")
        client.client = FakeRedis()
        assert await client.dequeue("jobs", timeout=1) is None

    asyncio.run(scenario())
