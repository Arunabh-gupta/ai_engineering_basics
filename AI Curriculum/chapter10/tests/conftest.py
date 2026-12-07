from __future__ import annotations

import json

import pytest

from tests.fake_redis import FakeRedis


@pytest.fixture
def fake_redis(monkeypatch):
    """Use an isolated in-memory Redis substitute for each test."""
    from redis_store import redis_service
    from services.chunking import chunking
    from utils import search

    client = FakeRedis()
    monkeypatch.setattr(redis_service, "redis_client", client)
    monkeypatch.setattr(chunking, "redis_client", client)
    monkeypatch.setattr(search, "redis_client", client)
    return client


@pytest.fixture
def mocked_embedding_client(monkeypatch):
    """Return deterministic query and chunk embeddings without provider calls."""
    from app import embedding_client as embedding_module
    from services.chunking import chunking
    from utils import search

    class MockEmbeddingClient:
        def __init__(self):
            self.calls = []

        def get_embeddings(self, texts: list[str]) -> list[float]:
            self.calls.append(texts)
            text = texts[0].casefold()
            if "alpha" in text or "first" in text:
                return [1.0, 0.0]
            if "beta" in text or "second" in text:
                return [0.0, 1.0]
            return [1.0, 0.0]

    client = MockEmbeddingClient()
    monkeypatch.setattr(embedding_module, "embedding_client", client)
    monkeypatch.setattr(chunking, "embedding_client", client)
    monkeypatch.setattr(search, "embedding_client", client)
    return client


@pytest.fixture
def seed_search_records(fake_redis):
    records = [
        {
            "chunk": {
                "document_id": "doc_alpha",
                "chunk_id": "doc_alpha_chunk_0",
                "chunk_index": 0,
                "chunk_text": "alpha first passage",
            },
            "embedding": [1.0, 0.0],
        },
        {
            "chunk": {
                "document_id": "doc_beta",
                "chunk_id": "doc_beta_chunk_0",
                "chunk_index": 0,
                "chunk_text": "beta second passage",
            },
            "embedding": [0.0, 1.0],
        },
        {
            "chunk": {
                "document_id": "doc_mixed",
                "chunk_id": "doc_mixed_chunk_0",
                "chunk_index": 0,
                "chunk_text": "alpha mixed passage",
            },
            "embedding": [0.8, 0.6],
        },
    ]
    fake_redis.set("DOCUMENT_CHUNKS", json.dumps(records))
    return records
