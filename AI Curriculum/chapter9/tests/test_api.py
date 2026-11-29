from fastapi.testclient import TestClient

from app.api import app
from models.SearchResponse import SearchResponse


def test_health_endpoint_returns_ok():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_search_endpoint_returns_results(
    monkeypatch, fake_redis, mocked_embedding_client, seed_search_records
):
    import app.api as api_module

    monkeypatch.setattr(
        api_module,
        "vector_search",
        lambda request: SearchResponse(
            query=request.query,
            results=[],
        ),
    )
    with TestClient(app) as client:
        response = client.post("/search", json={"query": "alpha query"})

    assert response.status_code == 200
    assert response.json() == {"query": "alpha query", "results": []}


def test_search_endpoint_rejects_empty_query():
    with TestClient(app) as client:
        response = client.post("/search", json={"query": "   "})

    assert response.status_code == 422
