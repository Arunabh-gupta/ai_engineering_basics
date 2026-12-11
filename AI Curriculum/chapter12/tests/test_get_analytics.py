import asyncio
from io import BytesIO

import pytest
from fastapi import HTTPException, UploadFile

from models.response.analysis_response_dto import AnalysisResponseDto
from services import get_analytics as analytics_module


def upload_with(content: bytes) -> UploadFile:
    return UploadFile(file=BytesIO(content), filename="document.txt")


def test_get_document_text_reads_utf8_upload():
    result = asyncio.run(
        analytics_module.get_document_text(upload_with("Hello async world".encode()))
    )

    assert result == "Hello async world"


def test_get_document_text_rejects_empty_upload():
    with pytest.raises(HTTPException) as error:
        asyncio.run(analytics_module.get_document_text(upload_with(b"   ")))

    assert error.value.status_code == 400
    assert error.value.detail == "The uploaded document is empty."


def test_get_document_text_rejects_invalid_utf8():
    with pytest.raises(HTTPException) as error:
        asyncio.run(analytics_module.get_document_text(upload_with(b"\xff\xfe")))

    assert error.value.status_code == 400
    assert error.value.detail == "Only UTF-8 text files are supported."


def test_main_runs_all_analyses_and_preserves_result_order(monkeypatch):
    async def summary(_text):
        return "summary"

    async def entities(_text):
        return '{"entities": ["Elizabeth"], "keywords": ["Darcy"]}'

    async def classification(_text):
        return '{"category": "literature", "confidence": 0.95}'

    monkeypatch.setattr(analytics_module, "get_summary", summary)
    monkeypatch.setattr(analytics_module, "get_entities_and_keywords", entities)
    monkeypatch.setattr(analytics_module, "get_document_classification", classification)

    result = asyncio.run(analytics_module.main("document text"))

    assert result == [
        "summary",
        '{"entities": ["Elizabeth"], "keywords": ["Darcy"]}',
        '{"category": "literature", "confidence": 0.95}',
    ]


def test_get_analytics_returns_partial_response_when_one_analysis_fails(monkeypatch):
    async def summary(_text):
        return "summary"

    async def entities(_text):
        raise TimeoutError("entity analysis timed out")

    async def classification(_text):
        return '{"category": "literature", "confidence": 0.95}'

    monkeypatch.setattr(analytics_module, "get_summary", summary)
    monkeypatch.setattr(analytics_module, "get_entities_and_keywords", entities)
    monkeypatch.setattr(analytics_module, "get_document_classification", classification)

    response = asyncio.run(
        analytics_module.get_analytics(upload_with(b"document text"))
    )

    assert isinstance(response, AnalysisResponseDto)
    assert response.summary == "summary"
    assert response.entities_and_keywords is None
    assert response.classification.category == "literature"
    assert response.errors[0].operation == "entities_and_keywords"
    assert "timed out" in response.errors[0].message
    assert response.time_taken >= 0
