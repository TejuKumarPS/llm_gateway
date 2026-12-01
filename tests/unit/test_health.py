"""Tests for the /healthz endpoint."""

from fastapi.testclient import TestClient

from app.main import app


def test_healthz_returns_200() -> None:
    client = TestClient(app)
    response = client.get("/healthz")
    assert response.status_code == 200
    data = response.json()
    assert data == {"status": "ok"}
