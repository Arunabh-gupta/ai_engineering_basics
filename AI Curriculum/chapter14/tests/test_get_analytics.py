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

    persisted = {"errors": [], "status": None, "record": None}

    async def create_request(_session, document_id):
        return type("Request", (), {"id": "request-1", "document_id": document_id})()

    async def create_error(_session, request_id, operation, message):
        persisted["errors"].append((request_id, operation, message))

    async def update_status(_session, request_id, status):
        persisted["status"] = status

    async def create_record(_session, request_id, **kwargs):
        persisted["record"] = (request_id, kwargs)

    monkeypatch.setattr(analytics_module, "create_request", create_request)
    monkeypatch.setattr(analytics_module, "create_analysis_error", create_error)
    monkeypatch.setattr(analytics_module, "update_request_status", update_status)
    monkeypatch.setattr(analytics_module, "create_analysis_record", create_record)

    response = asyncio.run(
        analytics_module.get_analytics(upload_with(b"document text"), object())
    )

    assert isinstance(response, AnalysisResponseDto)
    assert response.summary == "summary"
    assert response.entities_and_keywords is None
    assert response.classification.category == "literature"
    assert response.errors[0].operation == "entities_and_keywords"
    assert "timed out" in response.errors[0].message
    assert response.time_taken >= 0
    assert persisted["status"].value == "PARTIAL"
    assert persisted["record"][1]["classification_category"] == "literature"
    assert persisted["record"][1]["keywords"] == []


def test_get_analytics_persists_failed_status_when_all_analyses_fail(monkeypatch):
    async def failure(_text):
        raise TimeoutError("provider unavailable")

    monkeypatch.setattr(analytics_module, "get_summary", failure)
    monkeypatch.setattr(analytics_module, "get_entities_and_keywords", failure)
    monkeypatch.setattr(analytics_module, "get_document_classification", failure)

    persisted = {"errors": [], "status": None, "record": None}

    async def create_request(_session, document_id):
        return type("Request", (), {"id": "request-2", "document_id": document_id})()

    async def create_error(_session, request_id, operation, message):
        persisted["errors"].append(operation)

    async def update_status(_session, request_id, status):
        persisted["status"] = status

    async def create_record(_session, request_id, **kwargs):
        persisted["record"] = kwargs

    monkeypatch.setattr(analytics_module, "create_request", create_request)
    monkeypatch.setattr(analytics_module, "create_analysis_error", create_error)
    monkeypatch.setattr(analytics_module, "update_request_status", update_status)
    monkeypatch.setattr(analytics_module, "create_analysis_record", create_record)

    response = asyncio.run(
        analytics_module.get_analytics(upload_with(b"document text"), object())
    )

    assert len(response.errors) == 3
    assert persisted["status"].value == "FAILED"
    assert set(persisted["errors"]) == {
        "summary",
        "entities_and_keywords",
        "classification",
    }
    assert persisted["record"]["classification_category"] is None
    assert persisted["record"]["keywords"] == []
