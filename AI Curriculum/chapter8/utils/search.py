import json

from fastapi import HTTPException
from redis.exceptions import RedisError

from redis_store.redis_client import redis_client
from app.embedding_client import embedding_client
from models.SearchResponse import SearchResponse, SearchResult
from utils.similarity import cosine_similarity


def search(query, top_k=3, threshold=0.0, filters: dict | None = None) -> SearchResponse:
    """Search the chunk records cached in Redis by cosine similarity."""
    if top_k < 1:
        raise ValueError("top_k must be greater than zero")
    if not isinstance(threshold, (int, float)) or not -1.0 <= threshold <= 1.0:
        raise HTTPException(status_code=422, detail="threshold must be between -1.0 and 1.0")
    if not isinstance(query, str) or not query.strip():
        raise HTTPException(status_code=422, detail="query must not be empty")

    try:
        cached_chunks = redis_client.get("DOCUMENT_CHUNKS")
    except RedisError as error:
        raise HTTPException(status_code=503, detail="Redis is unavailable") from error
    if cached_chunks is None:
        raise HTTPException(
            status_code=404,
            detail="No document chunks are indexed. Create chunks before searching.",
        )

    chunk_records = json.loads(cached_chunks)
    if not chunk_records:
        raise HTTPException(
            status_code=404,
            detail="No document chunks are indexed. Create chunks before searching.",
        )

    try:
        query_embedding = embedding_client.get_embeddings([query])
    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail="Failed to create an embedding for the search query.",
        ) from error
    similarity_scores: list[SearchResult] = []
    filters = filters or {}

    for record in chunk_records:
        chunk = record["chunk"]
        if any(chunk.get(field) != value for field, value in filters.items()):
            continue
        score = cosine_similarity(query_embedding, record["embedding"])
        if score >= threshold:
            similarity_scores.append(
                SearchResult(
                    document_id=chunk["document_id"],
                    chunk_id=chunk["chunk_id"],
                    title=chunk["chunk_id"],
                    text=chunk["chunk_text"],
                    category="chunk",
                    score=score,
                )
            )

    top_k_scores = sorted(
        similarity_scores,
        key=lambda result: result.score,
        reverse=True,
    )[:top_k]
    return SearchResponse(query=query, results=top_k_scores)
