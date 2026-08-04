from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_rejects_wrong_length():
    response = client.post("/predict", json={"features": [0.0, 0.0]})
    assert response.status_code == 422


def test_predict_returns_valid_activity():
    features = [0.0] * 561
    response = client.post("/predict", json={"features": features})
    assert response.status_code == 200
    body = response.json()
    assert body["activity"] in [
        "WALKING",
        "WALKING_UPSTAIRS",
        "WALKING_DOWNSTAIRS",
        "SITTING",
        "STANDING",
        "LAYING",
    ]
    assert 0.0 <= body["confidence"] <= 1.0
