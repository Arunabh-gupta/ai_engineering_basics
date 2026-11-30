from __future__ import annotations

import hashlib
import json

from fastapi import HTTPException
from redis.exceptions import RedisError

from app.embedding_client import embedding_client
from models.Chunk import Chunk
from redis_store.redis_client import cache_key, redis_client
from services.chunking.strategies import ChunkingStrategy, FixedSizeChunkingStrategy


class Chunker:
    """Apply a strategy and optionally persist chunks and their embeddings."""

    def __init__(self, chunking_strategy: ChunkingStrategy | None = None):
        self.chunking_strategy = chunking_strategy or FixedSizeChunkingStrategy()

    def run(self, text: str, document_id: str | None = None) -> list[str] | list[Chunk]:
        if not text or not text.strip():
            raise ValueError("text cannot be empty")
        if document_id is None:
            return self.chunking_strategy.chunk(text.strip())
        if not document_id.strip():
            raise ValueError("document_id cannot be empty")
        return self._persist_chunks(text.strip(), document_id)

    def _persist_chunks(self, text: str, document_id: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        records: list[dict] = []
        strategy = self.chunking_strategy
        strategy_signature = repr(strategy.__dict__)

        for index, chunk_text in enumerate(strategy.chunk(text)):
            chunk_id = f"{document_id}_chunk_{index}"
            identity = hashlib.sha256(
                f"{document_id}\0{strategy.__class__.__name__}\0{strategy_signature}\0{index}\0{chunk_text}".encode("utf-8")
            ).hexdigest()
            chunk_key = cache_key("chunk", identity)
            embedding_key = cache_key("embedding", identity)

            try:
                cached_chunk = redis_client.get(chunk_key)
            except RedisError as error:
                raise HTTPException(status_code=503, detail="Redis is unavailable") from error
            if cached_chunk is not None:
                chunk = Chunk(**json.loads(cached_chunk))
            else:
                chunk = Chunk(
                    document_id=document_id,
                    chunk_id=chunk_id,
                    chunk_index=index,
                    chunk_text=chunk_text,
                )
                try:
                    redis_client.set(chunk_key, chunk.model_dump_json())
                except RedisError as error:
                    raise HTTPException(status_code=503, detail="Redis is unavailable") from error

            try:
                embedding = redis_client.get(embedding_key)
            except RedisError as error:
                raise HTTPException(status_code=503, detail="Redis is unavailable") from error
            if embedding is None:
                try:
                    embedding_value = embedding_client.get_embeddings([chunk.chunk_text])
                except Exception as error:
                    raise HTTPException(
                        status_code=502,
                        detail="Failed to create an embedding for a document chunk.",
                    ) from error
                try:
                    redis_client.set(embedding_key, json.dumps(embedding_value))
                except RedisError as error:
                    raise HTTPException(status_code=503, detail="Redis is unavailable") from error
            else:
                embedding_value = json.loads(embedding)

            chunks.append(chunk)
            records.append({"chunk": chunk.model_dump(mode="json"), "embedding": embedding_value})

        try:
            redis_client.set("DOCUMENT_CHUNKS", json.dumps(records))
        except RedisError as error:
            raise HTTPException(status_code=503, detail="Redis is unavailable") from error
        return chunks
