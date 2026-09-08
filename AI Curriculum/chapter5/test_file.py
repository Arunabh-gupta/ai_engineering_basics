from fastapi.testclient import TestClient
from models import AskResponse
from main import app

def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok"
    }

def test_ask_endpoint():
    with TestClient(app) as client:
        response = client.post("/ask", json={"message": "Hello how are you ?"})
    assert response.status_code == 200
    data = response.json()

    parsed_data = AskResponse.model_validate(data)
    
    # Business logic rules
    assert len(parsed_data.answer.strip()) > 0
    assert parsed_data.model == "nvidia/nemotron-3.5-lightning-30b-a3b"