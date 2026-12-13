from fastapi.testclient import TestClient

from app.api import app
from models.response.analysis_response_dto import (
    AnalysisResponseDto,
    Classification,
    EntitiesAndKeyWords,
)


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_document_analytics_endpoint_returns_analysis(monkeypatch):
    async def fake_get_analytics(_file, _session):
        return AnalysisResponseDto(
            summary="A short summary.",
            entities_and_keywords=EntitiesAndKeyWords(
                entities=["Elizabeth"],
                keywords=["Darcy"],
            ),
            classification=Classification(
                category="literature",
                confidence=0.95,
            ),
            time_taken=0.25,
        )

    import app.api as api_module

    async def fake_session():
        yield object()

    monkeypatch.setattr(api_module, "get_analytics", fake_get_analytics)
    app.dependency_overrides[api_module.get_session] = fake_session

    try:
        with TestClient(app) as client:
            response = client.post(
                "/document/analytics",
                files={"file": ("document.txt", b"A document", "text/plain")},
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["summary"] == "A short summary."
    assert body["classification"]["category"] == "literature"
    assert body["entities_and_keywords"]["keywords"] == ["Darcy"]
    assert body["errors"] == []
    assert body["time_taken"] == 0.25


def test_document_analytics_endpoint_rejects_missing_file():
    with TestClient(app) as client:
        response = client.post("/document/analytics")

    assert response.status_code == 422


def test_analysis_endpoint_returns_404_for_unknown_request(monkeypatch):
    import app.api as api_module

    async def fake_session():
        yield object()

    async def fake_get_analysis(_session, _request_id):
        return None

    monkeypatch.setattr(api_module, "get_analysis_by_request_id", fake_get_analysis)
    app.dependency_overrides[api_module.get_session] = fake_session

    try:
        with TestClient(app) as client:
            response = client.get("/analysis/does-not-exist")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 404


def test_analysis_list_endpoint_returns_pagination_metadata(monkeypatch):
    import app.api as api_module
    from datetime import datetime, timezone
    from models.response.analysis_request_list_response import (
        AnalysisRequestListResponse,
        AnalysisRequestSummary,
    )
    from repository.models import JobRequestStatus

    async def fake_session():
        yield object()

    async def fake_list(_session, limit, offset, document_id=None):
        return AnalysisRequestListResponse(
            items=[
                AnalysisRequestSummary(
                    id="request-1",
                    document_id=document_id or "document.txt",
                    status=JobRequestStatus.COMPLETED,
                    created_at=datetime.now(timezone.utc),
                    updated_at=datetime.now(timezone.utc),
                )
            ],
            total=1,
            limit=limit,
            offset=offset,
        )

    monkeypatch.setattr(api_module, "get_analysis_requests", fake_list)
    app.dependency_overrides[api_module.get_session] = fake_session

    try:
        with TestClient(app) as client:
            response = client.get("/analysis?limit=10&offset=20")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["total"] == 1
    assert response.json()["limit"] == 10
    assert response.json()["offset"] == 20
