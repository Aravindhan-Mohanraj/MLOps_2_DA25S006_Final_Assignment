"""Unit tests — FastAPI endpoint schemas and routing (no model loaded)."""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from backend.app.main import app


@pytest.fixture
def client():
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@patch("backend.app.model.is_loaded", return_value=False)
def test_health_returns_model_not_loaded(mock_loaded, client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is False


@patch("backend.app.model.is_loaded", return_value=False)
def test_ready_503_when_model_not_loaded(mock_loaded, client):
    resp = client.get("/ready")
    assert resp.status_code == 503


@patch("backend.app.model.is_loaded", return_value=True)
@patch("backend.app.model.get_model_version", return_value="3")
@patch("backend.app.model.predict", return_value={
    "verdict": "Good Fit",
    "confidence": 0.91,
    "probabilities": {"Good Fit": 0.91, "Potential Fit": 0.07, "Not Fit": 0.02},
})
def test_predict_returns_verdict(mock_pred, mock_ver, mock_loaded, client):
    resp = client.post("/predict", json={
        "resume_text": "Experienced Python developer with 5 years of ML experience.",
        "job_description": "Looking for a senior Python ML engineer.",
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["verdict"] == "Good Fit"
    assert "confidence" in data
    assert "probabilities" in data
    assert "inference_latency_ms" in data


def test_predict_rejects_empty_resume(client):
    resp = client.post("/predict", json={
        "resume_text": "",
        "job_description": "Some job description.",
    })
    assert resp.status_code == 422  # Pydantic validation error


def test_metrics_endpoint_accessible(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert b"resume_fit" in resp.content
