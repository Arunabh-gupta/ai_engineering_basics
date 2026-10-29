from similarity import cosine_similarity
from vector_store import all_records
from embedding_service import get_query_embedding
from models.SearchResponse import SearchResponse , SearchResult 
from embedding_client import embedding_client
import json

def search(query, top_k=3, threshold=0.0) -> SearchResponse:
    print(f"Inside search.py, search()")
    query_embedding = get_query_embedding(query, embedding_client)
    similarity_scores = []
    all_document_records = all_records()
    for record in all_document_records:
        score = cosine_similarity(query_embedding, record.embedding)
        print(score)
        if score >= threshold:
            vector_with_score = SearchResult(
                document_id=record.document_id,
                title=record.title,
                text=record.text,
                category=record.category,
                score=score
            )
            similarity_scores.append(vector_with_score)

    print(similarity_scores)
    top_k_scores = sorted(similarity_scores, key=lambda x: x.score)[:top_k]
    search_response = SearchResponse(
        query=query,
        results=top_k_scores
    )
    return search_response
