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
    async def fake_get_analytics(_file):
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

    monkeypatch.setattr(api_module, "get_analytics", fake_get_analytics)

    with TestClient(app) as client:
        response = client.post(
            "/document/analytics",
            files={"file": ("document.txt", b"A document", "text/plain")},
        )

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
