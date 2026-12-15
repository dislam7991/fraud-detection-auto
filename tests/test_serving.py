import pickle
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from autoinsurance.model_bundle import save_bundle
from autoinsurance.serving.app import app


def _small_model():
    """Train a small model so that the tests do not need the real model file."""
    X = pd.DataFrame({"vehicle_claim": [100, 200, 300, 9000, 9500, 9900]})
    y = np.array([0, 0, 0, 1, 1, 1])
    return LogisticRegression().fit(X, y)


@pytest.fixture
def model_path(tmp_path):
    path = tmp_path / "model.pkl"
    save_bundle(path, _small_model(), 0.5)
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
    assert body["threshold"] == 0.5


@pytest.mark.parametrize("offset, expected", [(-0.01, 1), (0.0, 1), (0.01, 0)])
def test_predict_applies_the_saved_threshold(tmp_path, monkeypatch, offset, expected):
    # model.predict() always uses 0.5, so it would label this claim the same way for each threshold.
    model = _small_model()
    claim = {"vehicle_claim": 4800}
    proba = float(model.predict_proba(pd.DataFrame([claim]))[0, 1])
    path = tmp_path / "model.pkl"
    save_bundle(path, model, proba + offset)
    monkeypatch.setenv("MODEL_PATH", str(path))
    with TestClient(app) as client:
        body = client.post("/predict", json={"features": claim}).json()
    assert body["proba"] == pytest.approx(proba)
    assert body["prediction"] == expected


def test_a_model_file_without_a_threshold_is_not_served(tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    joblib.dump(_small_model(), path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "degraded"
        reply = client.post("/predict", json={"features": {"vehicle_claim": 1}})
    assert reply.status_code == 500
    assert "threshold" in reply.json()["detail"]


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
