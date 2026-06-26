import os
import pytest
import requests
from datetime import datetime

# Base URL for the FastAPI backend. Adjust if you run on a different host/port.
BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

@pytest.fixture(scope="session")
def client():
    """Simple wrapper returning the base URL for use in tests."""
    return BASE_URL

# --------------------------
#  Health endpoint
# --------------------------
def test_health_check(client):
    response = requests.get(f"{client}/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"

# --------------------------
#  Prediction endpoint
# --------------------------
VALID_PREDICT_PAYLOAD = {
    "PM25": 35.0,
    "PM10": 80.0,
    "NO2": 30.0,
    "SO2": 5.0,
    "CO": 0.8,
    "O3": 20.0,
    "Temperature": 28.0,
    "Humidity": 55.0,
    "WindSpeed": 3.0,
    "TrafficProxy": 0.6,
    "Hour": 12,
    "DayOfWeek": 2,
    "Month": 5,
}

def test_predict_success(client):
    response = requests.post(f"{client}/predict", json=VALID_PREDICT_PAYLOAD)
    assert response.status_code == 200
    data = response.json()
    expected_keys = [
        "predicted_aqi",
        "aqi_category",
        "advisory_action",
        "action_label",
        "q_values",
        "rl_reasoning",
        "shap_values",
        "feature_importance",
        "input_features",
    ]
    for key in expected_keys:
        assert key in data
    assert isinstance(data["predicted_aqi"], (float, int))
    assert isinstance(data["aqi_category"], str)
    assert isinstance(data["advisory_action"], int)
    assert isinstance(data["action_label"], str)

def test_predict_missing_field(client):
    payload = VALID_PREDICT_PAYLOAD.copy()
    payload.pop("PM25")
    response = requests.post(f"{client}/predict", json=payload)
    assert response.status_code == 422

# --------------------------
#  Routing endpoint
# --------------------------
def test_route_success(client):
    payload = {"source": "Alandi", "destination": "Bhosari"}
    response = requests.post(f"{client}/route", json=payload)
    assert response.status_code == 200
    data = response.json()
    for key in ["distance_route", "exposure_route", "recommendation"]:
        assert key in data
    assert isinstance(data["distance_route"], (float, int))
    assert isinstance(data["exposure_route"], (float, int))

def test_route_invalid_node(client):
    payload = {"source": "unknown", "destination": "Bhosari"}
    response = requests.post(f"{client}/route", json=payload)
    assert response.status_code == 400

# --------------------------
#  Metrics endpoint
# --------------------------
def test_metrics(client):
    response = requests.get(f"{client}/metrics")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)
    for top_key in ["prediction_metrics", "rl_metrics"]:
        assert top_key in data
    assert isinstance(data["prediction_metrics"], dict)
    assert isinstance(data["rl_metrics"], dict)

# --------------------------
#  Reward‑curve endpoint
# --------------------------
def test_reward_curve(client):
    response = requests.get(f"{client}/reward-curve")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)
    assert "reward_history" in data and isinstance(data["reward_history"], list)
    assert "episodes" in data and isinstance(data["episodes"], int)

# --------------------------
#  Nodes endpoint
# --------------------------
def test_nodes(client):
    response = requests.get(f"{client}/nodes")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)
    assert "nodes" in data and isinstance(data["nodes"], list)
    if data["nodes"]:
        assert isinstance(data["nodes"][0], dict)
        assert "id" in data["nodes"][0]

# --------------------------
#  Graph endpoint
# --------------------------
def test_graph(client):
    response = requests.get(f"{client}/graph")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)
    assert data.get("type") == "FeatureCollection"
    assert isinstance(data.get("features"), list)

# --------------------------
#  Zone‑stats endpoint
# --------------------------
def test_zone_stats(client):
    response = requests.get(f"{client}/zone-stats")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)
    assert "current_hour" in data and isinstance(data["current_hour"], int)
    assert "zone_stats" in data

# --------------------------
#  Zone‑AQI endpoint
# --------------------------
def test_zone_aqi(client):
    response = requests.get(f"{client}/zone-aqi")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)
    assert "hour" in data and isinstance(data["hour"], int)
    assert "zone_aqi" in data and isinstance(data["zone_aqi"], dict)
    for zone_info in data["zone_aqi"].values():
        assert "aqi" in zone_info and isinstance(zone_info["aqi"], (float, int))
        assert "category" in zone_info and isinstance(zone_info["category"], str)

# --------------------------
#  Analytics endpoint
# --------------------------
def test_analytics(client):
    response = requests.get(f"{client}/analytics")
    assert response.status_code == 200
    data = response.json()
    for top_key in ["zone_hourly_aqi", "ml_metrics", "reward_history"]:
        assert top_key in data
    assert isinstance(data["zone_hourly_aqi"], dict)
    assert isinstance(data["ml_metrics"], dict)
    assert isinstance(data["reward_history"], list)

# --------------------------
#  SHAP‑summary image endpoint – should return 200 when image exists
# --------------------------
def test_shap_summary_image_exists(client):
    response = requests.get(f"{client}/models/shap-summary")
    assert response.status_code == 200
    assert response.headers.get("content-type") == "image/png"
