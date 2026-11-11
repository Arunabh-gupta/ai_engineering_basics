from __future__ import annotations

import hashlib
import json

from models.Chunk import Chunk
from app.embedding_client import embedding_client
from redis_store.redis_client import cache_key, redis_client


def get_document_chunks(
    text: str,
    document_id: str,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> list[Chunk]:
    """Split text into fixed-size overlapping chunks."""
    if not text or not text.strip():
        raise ValueError("text cannot be empty")
    if not document_id or not document_id.strip():
        raise ValueError("document_id cannot be empty")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    
    normalized_text = text.strip()
    step = chunk_size - overlap
    chunks: list[Chunk] = []
    document_chunk_records: list[dict] = []
    start = 0
    chunk_index = 0

    while start < len(normalized_text):
        end = min(start + chunk_size, len(normalized_text))
        chunk_text = normalized_text[start:end].strip()

        if chunk_text:
            new_chunk_id = f"{document_id}_chunk_{chunk_index}"
            # Include the text and chunking parameters so changed documents do
            # not accidentally reuse stale content under the same document ID.
            identity = hashlib.sha256(
                f"{document_id}\0{chunk_size}\0{overlap}\0{chunk_index}\0{chunk_text}".encode("utf-8")
            ).hexdigest()
            chunk_key = cache_key("chunk", identity)
            embedding_key = cache_key("embedding", identity)

            cached_chunk = redis_client.get(chunk_key)
            if cached_chunk is not None:
                new_chunk = Chunk(**json.loads(cached_chunk))
            else:
                new_chunk = Chunk(
                    document_id=document_id,
                    chunk_id=new_chunk_id,
                    chunk_index=chunk_index,
                    chunk_text=chunk_text,
                )
                redis_client.set(chunk_key, new_chunk.model_dump_json())

            # Retain embeddings in Redis and use them to avoid repeating the
            # expensive embedding request on subsequent chunking calls.
            cached_embedding = redis_client.get(embedding_key)
            if cached_embedding is None:
                chunk_embedding = embedding_client.get_embeddings([new_chunk.chunk_text])
                redis_client.set(embedding_key, json.dumps(chunk_embedding))
            else:
                chunk_embedding = json.loads(cached_embedding)

            chunks.append(new_chunk)
            document_chunk_records.append(
                {
                    "chunk": new_chunk.model_dump(mode="json"),
                    "embedding": chunk_embedding,
                }
            )
            chunk_index += 1

        if end == len(normalized_text):
            break
        start += step

    redis_client.set("DOCUMENT_CHUNKS", json.dumps(document_chunk_records))
    return chunks
