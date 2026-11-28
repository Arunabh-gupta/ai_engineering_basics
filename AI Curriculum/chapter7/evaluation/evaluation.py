from __future__ import annotations

from fastapi import UploadFile
from fastapi import HTTPException

from models.EvaluationResult import EvaluationResult
from models.SearchResponse import SearchResult
from utils.search import search
from utils.get_json_from_file_upload import get_json_from_file_upload


def get_top_k_documents(query: str, top_k: int) -> list[SearchResult]:
    """Return the highest scoring documents for a query."""
    if top_k < 1:
        raise ValueError("top_k must be greater than zero")

    response = search(query, top_k=top_k)
    return sorted(response.results, key=lambda result: result.score, reverse=True)[:top_k]


async def get_queries_evaluation(
    file: UploadFile,
    top_k: int,
) -> list[EvaluationResult]:
    """Evaluate uploaded queries against their top-k retrieved documents.

    A retrieved document is relevant if it contains at least one expected
    topic or relevant keyword from the query definition.
    """
    if top_k < 1:
        raise ValueError("top_k must be greater than zero")

    queries = await get_json_from_file_upload(file)
    if not isinstance(queries, list):
        raise HTTPException(status_code=400, detail="Malformed upload: JSON must contain a list of queries.")

    results: list[EvaluationResult] = []
    for query_data in queries:
        if not isinstance(query_data, dict) or not isinstance(query_data.get("query"), str) or not query_data["query"].strip():
            raise HTTPException(status_code=400, detail="Malformed upload: every query must include a non-empty query string.")
        if "query_id" not in query_data:
            raise HTTPException(status_code=400, detail="Malformed upload: every query must include query_id.")
        query_text = query_data["query"]
        expected_terms = [
            *query_data.get("expected_topics", []),
            *query_data.get("relevant_keywords", []),
        ]
        documents = get_top_k_documents(query_text, top_k)

        relevant_documents = [
            document
            for document in documents
            if any(
                term.casefold() in f"{document.title} {document.text}".casefold()
                for term in expected_terms
                if term
            )
        ]
        mean_similarity_score = (
            sum(document.score for document in documents) / len(documents)
            if documents
            else 0.0
        )

        results.append(
            EvaluationResult(
                query=query_text,
                query_id=query_data["query_id"],
                recall_k=bool(relevant_documents),
                precision_k=len(relevant_documents),
                mean_similarity_score=mean_similarity_score,
            )
        )

    return results
