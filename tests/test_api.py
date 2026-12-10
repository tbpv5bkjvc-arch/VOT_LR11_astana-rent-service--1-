from fastapi.testclient import TestClient

from app.main import app


BASE_FLAT = {
    "district": "Есиль",
    "rooms": 1,
    "area": 33.1,
    "floor": 2,
    "floors": 16,
    "year": 1994,
    "furniture": "yes",
    "dist_center": 3.3,
    "price": 165000,
    "photos": 1,
}


def test_health_and_predict_valid():
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok"}

        pred_resp = client.post("/predict", json=BASE_FLAT)
        assert pred_resp.status_code == 200
        body = pred_resp.json()
        assert "probability" in body
        assert 0.0 <= body["probability"] <= 1.0


def test_predict_rejects_floor_above_floors():
    with TestClient(app) as client:
        payload = {**BASE_FLAT, "floor": 20, "floors": 16}
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422


def test_predict_rejects_extra_field():
    with TestClient(app) as client:
        payload = {**BASE_FLAT, "photo": 15}
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422


def test_predict_rejects_invalid_furniture():
    with TestClient(app) as client:
        payload = {**BASE_FLAT, "furniture": "maybe"}
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422
