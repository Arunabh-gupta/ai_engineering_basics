from __future__ import annotations

import asyncio
import json
import operator
from tempfile import SpooledTemporaryFile
from typing import Any

from fastapi import UploadFile

from evaluation.evaluation import get_queries_evaluation
from models.CreateChunksRequest import CreateChunksRequest
from models.SearchRequest import SearchRequest
from models.ToolArguments import (
    CalculateArguments,
    CreateChunksArguments,
    EvaluateArguments,
    HoroscopeArguments,
    NoArguments,
    SearchArguments,
)
from services.ai_service import answer
from services.chunking.service import create_document_chunks
from services.vector_search_service import vector_search


def get_horoscope(sign):
    return f"{sign}: Next Tuesday you will befriend a baby otter."

OPERATIONS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,   # Use operator.floordiv for '//'
    "%": operator.mod,
}

def calculate(a: int, b: int, sign: str):
    if not isinstance(a, int) or not isinstance(b, int):
        raise TypeError("Both 'a' and 'b' must be integers.")
        
    if sign not in OPERATIONS:
        raise ValueError(f"Invalid operator: '{sign}'")
        
    if sign in ("/", "%") and b == 0:
        raise ZeroDivisionError("Cannot divide or modulo by zero.")
        
    return OPERATIONS[sign](a, b)


def health() -> dict[str, str]:
    """Return the health status exposed by the API."""
    return {"status": "ok"}


def search_documents(
    query: str,
    top_k: int = 3,
    threshold: float = 0.0,
) -> dict[str, Any]:
    """Search indexed documents using serializable tool arguments."""
    request = SearchRequest(query=query, top_k=top_k, threshold=threshold)
    return vector_search(request).model_dump(mode="json")


def ask_question(
    query: str,
    top_k: int = 3,
    threshold: float = 0.0,
) -> dict[str, Any]:
    """Ask the RAG service a question and return its structured response."""
    request = SearchRequest(query=query, top_k=top_k, threshold=threshold)
    return answer(request).model_dump(mode="json")


def create_chunks(
    text: str,
    document_id: str,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> dict[str, Any]:
    """Create document chunks from plain text for agent tool calls."""
    request = CreateChunksRequest(
        text=text,
        document_id=document_id,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    return create_document_chunks(request).model_dump(mode="json")


def evaluate_questions(
    questions: list[dict[str, Any]],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Run the evaluation endpoint logic on JSON-serializable question data."""
    temporary_file = SpooledTemporaryFile(mode="w+b")
    temporary_file.write(json.dumps(questions).encode("utf-8"))
    temporary_file.seek(0)
    upload = UploadFile(file=temporary_file, filename="evaluation_questions.json")

    try:
        results = asyncio.run(get_queries_evaluation(upload, top_k))
    finally:
        temporary_file.close()

    return [result.model_dump(mode="json") for result in results]


FUNCTION_MAP = {
    "get_horoscope": get_horoscope,
    "calculate": calculate,
    "health": health,
    "search_documents": search_documents,
    "ask_question": ask_question,
    "create_chunks": create_chunks,
    "evaluate_questions": evaluate_questions,
}


ARGUMENT_MODELS = {
    "get_horoscope": HoroscopeArguments,
    "calculate": CalculateArguments,
    "health": NoArguments,
    "search_documents": SearchArguments,
    "ask_question": SearchArguments,
    "create_chunks": CreateChunksArguments,
    "evaluate_questions": EvaluateArguments,
}

