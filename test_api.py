from pathlib import Path
import sys
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.main import app  # noqa: E402

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_regular_prediction():
    response = client.post("/predict", json={
        "occupancy": 62, "arrivals": 8, "visitors": 3, "departures": 12
    })
    assert response.status_code == 200
    assert response.json()["prediction"] in ["At Risk", "Normal"]
    assert 0 <= response.json()["risk_probability"] <= 1


def test_festival_prediction():
    response = client.post("/predict", json={
        "occupancy": 88, "arrivals": 24, "visitors": 35, "departures": 5
    })
    assert response.status_code == 200
    assert response.json()["prediction"] in ["At Risk", "Normal"]


def test_invalid_occupancy_is_rejected():
    response = client.post("/predict", json={
        "occupancy": 150, "arrivals": 10, "visitors": 5, "departures": 2
    })
    assert response.status_code == 422
