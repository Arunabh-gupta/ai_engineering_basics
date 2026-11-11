import json

from redis_store.redis_client import redis_client
from app.embedding_client import embedding_client
from models.SearchResponse import SearchResponse, SearchResult
from utils.similarity import cosine_similarity


def search(query, top_k=3, threshold=0.0) -> SearchResponse:
    """Search the chunk records cached in Redis by cosine similarity."""
    if top_k < 1:
        raise ValueError("top_k must be greater than zero")

    cached_chunks = redis_client.get("DOCUMENT_CHUNKS")
    if cached_chunks is None:
        raise ValueError(
            "No document chunks are cached in Redis. Create chunks before searching."
        )

    chunk_records = json.loads(cached_chunks)
    query_embedding = embedding_client.get_embeddings([query])
    similarity_scores: list[SearchResult] = []

    for record in chunk_records:
        chunk = record["chunk"]
        score = cosine_similarity(query_embedding, record["embedding"])
        if score >= threshold:
            similarity_scores.append(
                SearchResult(
                    document_id=chunk["document_id"],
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
