import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from autoinsurance.serving.app import app


@pytest.fixture
def model_path(tmp_path):
    """Train a small model so that the tests do not need the real model file."""
    X = pd.DataFrame({"vehicle_claim": [100, 200, 300, 9000, 9500, 9900]})
    y = np.array([0, 0, 0, 1, 1, 1])
    path = tmp_path / "model.pkl"
    joblib.dump(LogisticRegression().fit(X, y), path)
    return path


def test_health_is_ok_when_the_model_loads(model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as client:
        reply = client.get("/health")
    assert reply.status_code == 200
    assert reply.json()["status"] == "ok"


def test_health_is_degraded_when_the_model_file_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "no_such_file.pkl"))
    with TestClient(app) as client:
        reply = client.get("/health")
    assert reply.status_code == 200
    assert reply.json()["status"] == "degraded"


def test_predict_returns_a_label_and_a_probability(model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as client:
        reply = client.post("/predict", json={"features": {"vehicle_claim": 9800}})
    assert reply.status_code == 200
    body = reply.json()
    assert body["prediction"] == 1
    assert 0.5 < body["proba"] <= 1.0


def test_predict_rejects_a_request_without_features(model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as client:
        reply = client.post("/predict", json={"wrong_key": {}})
    assert reply.status_code == 422


def test_predict_returns_500_when_the_model_file_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "no_such_file.pkl"))
    with TestClient(app) as client:
        reply = client.post("/predict", json={"features": {"vehicle_claim": 1}})
    assert reply.status_code == 500
