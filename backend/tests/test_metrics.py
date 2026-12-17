from fastapi.testclient import TestClient

from backend.app import main
from backend.app.server import app
from backend.tests.test_api import FakeInspector, png_bytes


def test_metrics_exposed(monkeypatch):
    monkeypatch.setattr(main, "inspector", FakeInspector())
    c = TestClient(app)
    c.post("/predict", files={"file": ("a.png", png_bytes(), "image/png")})
    body = c.get("/metrics").text
    assert "inspectai_requests_total" in body
    assert 'endpoint="/predict"' in body
    assert "inspectai_request_latency_seconds_bucket" in body


def test_cors_header(monkeypatch):
    c = TestClient(app)
    r = c.get("/health", headers={"Origin": "http://localhost:5173"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"
