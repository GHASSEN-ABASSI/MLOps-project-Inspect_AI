import io
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, UnidentifiedImageError

from backend.app import main


class FakeInspector:
    def predict(self, image_bytes, confidence=0.25):
        return {
            "image_width": 32,
            "image_height": 32,
            "number_of_detections": 1,
            "latency": 12.5,
            "detections": [{
                "class_id": 0,
                "class_name": "defect",
                "confidence": 0.9,
                "box": [1.0, 1.0, 10.0, 10.0],
                "polygon": [[1.0, 1.0], [10.0, 1.0], [10.0, 10.0]],
            }],
        }

    def predict_annotated(self, image_bytes, confidence=0.25):
        return b"fake-png"


class BrokenInspector:
    def predict(self, image_bytes, confidence=0.25):
        raise RuntimeError("boom")

    predict_annotated = predict


class CorruptImageInspector:
    def predict(self, image_bytes, confidence=0.25):
        raise UnidentifiedImageError("bad image")

    predict_annotated = predict


def png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def make_client(monkeypatch, inspector=None):
    monkeypatch.setattr(main, "inspector", inspector or FakeInspector())
    return TestClient(main.app)


def test_home(monkeypatch):
    assert make_client(monkeypatch).get("/").status_code == 200


def test_health(monkeypatch):
    r = make_client(monkeypatch).get("/health")
    assert r.status_code == 200 and r.json()["status"] == "healthy"


def test_predict_ok(monkeypatch):
    r = make_client(monkeypatch).post(
        "/predict", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    assert r.json()["number_of_detections"] == 1


def test_predict_rejects_non_image(monkeypatch):
    r = make_client(monkeypatch).post(
        "/predict", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_predict_rejects_bad_confidence(monkeypatch):
    r = make_client(monkeypatch).post(
        "/predict?confidence=2",
        files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 400


def test_predict_rejects_empty_file(monkeypatch):
    r = make_client(monkeypatch).post(
        "/predict", files={"file": ("a.png", b"", "image/png")})
    assert r.status_code == 400


def test_predict_internal_error(monkeypatch):
    r = make_client(monkeypatch, BrokenInspector()).post(
        "/predict", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 500


def test_predict_visual_png(monkeypatch):
    r = make_client(monkeypatch).post(
        "/predict/visual", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"


def test_predict_visual_rejects_non_image(monkeypatch):
    r = make_client(monkeypatch).post(
        "/predict/visual", files={"file": ("a.txt", b"x", "text/plain")})
    assert r.status_code == 400


def test_predict_rejects_corrupt_image(monkeypatch):
    r = make_client(monkeypatch, CorruptImageInspector()).post(
        "/predict", files={"file": ("bad.png", b"not-a-png", "image/png")})
    assert r.status_code == 400


def test_predict_rejects_oversized_file(monkeypatch):
    monkeypatch.setattr(main, "MAX_FILE_SIZE_BYTES", 10)
    r = make_client(monkeypatch).post(
        "/predict", files={"file": ("big.png", b"x" * 11, "image/png")})
    assert r.status_code == 413


def test_predict_visual_rejects_bad_confidence(monkeypatch):
    r = make_client(monkeypatch).post(
        "/predict/visual?confidence=-0.1",
        files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 400


def test_predict_visual_rejects_empty_file(monkeypatch):
    r = make_client(monkeypatch).post(
        "/predict/visual", files={"file": ("a.png", b"", "image/png")})
    assert r.status_code == 400


def test_predict_visual_internal_error(monkeypatch):
    r = make_client(monkeypatch, BrokenInspector()).post(
        "/predict/visual", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 500


@pytest.mark.parametrize("route", ["/predict", "/predict/visual"])
def test_health_answers_during_a_prediction(monkeypatch, route):
    started, release = threading.Event(), threading.Event()
    released_in_time = []

    class SlowInspector(FakeInspector):
        def predict(self, image_bytes, confidence=0.25):
            started.set()
            released_in_time.append(release.wait(5))
            return super().predict(image_bytes, confidence)

        def predict_annotated(self, image_bytes, confidence=0.25):
            self.predict(image_bytes, confidence)
            return b"fake-png"

    # "with" : toutes les requêtes partagent la même boucle, comme en production
    with make_client(monkeypatch, SlowInspector()) as client, \
            ThreadPoolExecutor(1) as pool:
        prediction = pool.submit(
            client.post, route,
            files={"file": ("a.png", png_bytes(), "image/png")})
        assert started.wait(5)
        assert client.get("/health").status_code == 200
        release.set()
        assert prediction.result(10).status_code == 200
    assert released_in_time == [True]
