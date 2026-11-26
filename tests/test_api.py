import pytest
from fastapi.testclient import TestClient

from api.main import app, predictor
from api.predictor import GBFSPredictor


@pytest.fixture(scope="module")
def client():
    predictor.tracking_uri = "sqlite:///mlflow.db"
    predictor.model_uri = "models:/GBFSBikeAvailabilityRegressor/Production"
    predictor.load_model()

    with TestClient(app) as test_client:
        yield test_client


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "service" in data
    assert "version" in data
    assert data["docs_url"] == "/docs"


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "gbfs-api-service"
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_model_info_endpoint(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert data["model_name"] == "GBFSBikeAvailabilityRegressor"
    assert data["model_version"] == "3"
    assert data["run_id"] == "7a1a6c9ab27a44378c36b69a6072f9e3"
    assert len(data["features"]) == 14
    assert len(data["targets"]) == 2


def test_predict_endpoint_valid_single_station(client):
    payload = {
        "station_id": "test-station-01",
        "capacity": 25.0,
        "num_bikes_available": 10.0,
        "num_docks_available": 15.0,
        "is_installed": 1.0,
        "is_renting": 1.0,
        "is_returning": 1.0,
        "collected_hour_utc": 14.0,
        "collected_day_of_week_utc": 2.0,
        "is_weekend_utc": 0.0,
        "bike_availability_ratio": 0.4,
        "dock_availability_ratio": 0.6,
        "previous_num_bikes_available": 9.0,
        "previous_num_docks_available": 16.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["model_version"] == "3"
    assert len(data["predictions"]) == 1

    item = data["predictions"][0]
    assert item["station_id"] == "test-station-01"
    assert isinstance(item["predicted_num_bikes_30m"], float)
    assert isinstance(item["predicted_num_docks_30m"], float)


def test_predict_endpoint_batch_stations(client):
    station_a = {
        "station_id": "station-alpha",
        "capacity": 20.0,
        "num_bikes_available": 5.0,
        "num_docks_available": 15.0,
        "is_installed": 1.0,
        "is_renting": 1.0,
        "is_returning": 1.0,
        "collected_hour_utc": 8.0,
        "collected_day_of_week_utc": 1.0,
        "is_weekend_utc": 0.0,
        "bike_availability_ratio": 0.25,
        "dock_availability_ratio": 0.75,
        "previous_num_bikes_available": 4.0,
        "previous_num_docks_available": 16.0,
    }
    station_b = {
        "station_id": "station-beta",
        "capacity": 30.0,
        "num_bikes_available": 20.0,
        "num_docks_available": 10.0,
        "is_installed": 1.0,
        "is_renting": 1.0,
        "is_returning": 1.0,
        "collected_hour_utc": 8.0,
        "collected_day_of_week_utc": 1.0,
        "is_weekend_utc": 0.0,
        "bike_availability_ratio": 0.667,
        "dock_availability_ratio": 0.333,
        "previous_num_bikes_available": 19.0,
        "previous_num_docks_available": 11.0,
    }
    response = client.post("/predict", json={"stations": [station_a, station_b]})
    assert response.status_code == 200
    data = response.json()
    assert len(data["predictions"]) == 2
    assert data["predictions"][0]["station_id"] == "station-alpha"
    assert data["predictions"][1]["station_id"] == "station-beta"


def test_predict_endpoint_invalid_input(client):
    response = client.post("/predict", json={"invalid_field": 123})
    assert response.status_code == 422


def test_predictor_does_not_silently_fallback_without_opt_in(monkeypatch):
    monkeypatch.delenv("ALLOW_SQLITE_FALLBACK", raising=False)
    monkeypatch.setattr(
        "mlflow.pyfunc.load_model",
        lambda _uri: (_ for _ in ()).throw(ConnectionError("mlflow-server unreachable")),
    )
    strict_predictor = GBFSPredictor(tracking_uri="http://mlflow-server:5000")
    with pytest.raises(ConnectionError, match="mlflow-server unreachable"):
        strict_predictor.load_model()
