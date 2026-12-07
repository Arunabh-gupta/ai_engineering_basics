from __future__ import annotations

from typing import Any

from fastapi import HTTPException, UploadFile

from models.EvaluationResult import EvaluationResult
from models.SearchResponse import SearchResult
from models.SourceReference import SourceReference
from utils.get_json_from_file_upload import get_json_from_file_upload
from utils.search import search


def get_top_k_documents(query: str, top_k: int) -> list[SearchResult]:
    if top_k < 1:
        raise ValueError("top_k must be greater than zero")
    response = search(query, top_k=top_k)
    return sorted(response.results, key=lambda result: result.score, reverse=True)


def _source_from_dict(value: Any, field_name: str) -> SourceReference:
    if not isinstance(value, dict):
        raise HTTPException(status_code=400, detail=f"Malformed {field_name} source reference.")
    try:
        return SourceReference(
            document_id=value["document_id"],
            chunk_id=value["chunk_id"],
            score=float(value.get("score", 0.0)),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=f"Malformed {field_name} source reference.") from error


def _retrieved_source(result: SearchResult) -> SourceReference:
    return SourceReference(
        document_id=result.document_id,
        chunk_id=result.chunk_id,
        score=result.score,
    )


async def get_queries_evaluation(
    file: UploadFile,
    top_k: int = 3,
) -> list[EvaluationResult]:
    """Evaluate retrieval against expected source references without LLM calls."""
    if top_k < 1:
        raise HTTPException(status_code=422, detail="top_k must be greater than zero")

    questions = await get_json_from_file_upload(file)
    if not isinstance(questions, list):
        raise HTTPException(status_code=400, detail="JSON must contain a list of questions.")

    results: list[EvaluationResult] = []
    for question_data in questions:
        if not isinstance(question_data, dict):
            raise HTTPException(status_code=400, detail="Each evaluation item must be an object.")

        query_id = question_data.get("query_id")
        question = question_data.get("question")
        expected_values = question_data.get("expected_values", {})
        if not isinstance(query_id, str) or not query_id.strip():
            raise HTTPException(status_code=400, detail="Every item needs a query_id.")
        if not isinstance(question, str) or not question.strip():
            raise HTTPException(status_code=400, detail="Every item needs a question.")
        if not isinstance(expected_values, dict):
            raise HTTPException(status_code=400, detail=f"expected_values must be an object for {query_id}.")

        expected_answer = expected_values.get("answer")
        if expected_answer is not None and not isinstance(expected_answer, str):
            raise HTTPException(status_code=400, detail=f"expected answer must be a string for {query_id}.")

        raw_expected_sources = expected_values.get("sources", [])
        if not isinstance(raw_expected_sources, list):
            raise HTTPException(status_code=400, detail=f"expected sources must be a list for {query_id}.")
        expected_sources = [_source_from_dict(source, "expected") for source in raw_expected_sources]

        retrieved_sources = [
            _retrieved_source(result)
            for result in get_top_k_documents(question, top_k)
        ]
        expected_ids = {(source.document_id, source.chunk_id) for source in expected_sources}
        matched_sources = [
            source for source in retrieved_sources
            if (source.document_id, source.chunk_id) in expected_ids
        ]
        mean_score = (
            sum(source.score for source in retrieved_sources) / len(retrieved_sources)
            if retrieved_sources else 0.0
        )

        if not expected_sources:
            status = "not_labeled"
            precision = None
            recall = None
        else:
            status = "matched" if matched_sources else "missed"
            precision = len(matched_sources) / len(retrieved_sources) if retrieved_sources else 0.0
            recall = len(matched_sources) / len(expected_sources)

        results.append(EvaluationResult(
            query_id=query_id,
            question=question,
            expected_answer=expected_answer,
            expected_sources=expected_sources,
            retrieved_sources=retrieved_sources,
            matched_sources=matched_sources,
            retrieval_status=status,
            precision_at_k=precision,
            recall_at_k=recall,
            mean_similarity_score=mean_score,
        ))

    return results
