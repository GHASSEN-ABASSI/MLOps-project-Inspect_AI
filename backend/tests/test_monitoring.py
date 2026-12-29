import io

from fastapi.testclient import TestClient
from PIL import Image

from backend.app import main, monitoring
from backend.app.server import app


class Inspector:
    def predict(self, image_bytes, confidence=0.25):
        return {
            "image_width": 32,
            "image_height": 32,
            "number_of_detections": 0,
            "latency": 1.0,
            "detections": [],
        }


def send(client, level, count):
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (level, level, level)).save(buffer, "PNG")
    for _ in range(count):
        files = {"file": ("a.png", buffer.getvalue(), "image/png")}
        assert client.post("/predict", files=files).status_code == 200


def test_drift_is_detected_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("MONITORING_DIR", str(tmp_path))
    monkeypatch.setenv("DRIFT_MIN_OBSERVATIONS", "10")
    monkeypatch.setattr(main, "inspector", Inspector())
    client = TestClient(app)
    assert client.get("/monitoring/status").status_code == 503
    send(client, 200, 20)
    (tmp_path / "predictions.csv").replace(tmp_path / "reference.csv")
    send(client, 60, 20)
    status = client.get("/monitoring/status").json()
    assert status["features"]["brightness_mean"]["drifted"]
    assert status["should_retrain"]
    assert (tmp_path / "drift_status.json").exists()
    assert monitoring.data_dir() == tmp_path


def rows(confidence, count=200):
    row = {name: 1.0 for name in monitoring.NUMERICAL}
    row.update({name: "x" for name in monitoring.CATEGORICAL})
    row["model_confidence"] = confidence
    return [dict(row) for _ in range(count)]


def test_confidence_drift_is_seen_when_reference_is_all_zero():
    changed = monitoring.compare(rows(0.0), rows(0.9))
    assert changed["features"]["model_confidence"]["drifted"]
    same = monitoring.compare(rows(0.0), rows(0.0))
    assert not same["should_retrain"]
