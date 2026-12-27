import os
import sys
import tempfile
import types
from pathlib import Path

os.environ["MONITORING_DIR"] = tempfile.mkdtemp()

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "best.pt"

# inference.py importe ultralytics et charge best.pt à l'import : on le simule
fake = types.ModuleType("ultralytics")


class FakeYOLO:
    names = {0: "defect"}

    def __init__(self, *args, **kwargs):
        pass


fake.YOLO = FakeYOLO
sys.modules["ultralytics"] = fake

_created = False
if not MODEL.exists():
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    MODEL.write_bytes(b"")
    _created = True


def pytest_sessionfinish(session, exitstatus):
    if _created:
        MODEL.unlink(missing_ok=True)
