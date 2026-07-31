from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health():
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"


def test_ask():
    response = client.post(
        "/ask",
        json={
            "question": "How does A-CNN process point clouds?"
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert "answer" in data

    assert "sources" in data

    assert isinstance(data["sources"], list)

    assert len(data["sources"]) > 0