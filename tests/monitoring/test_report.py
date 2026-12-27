import pytest

pytest.importorskip("evidently")

from scripts.make_sample_data import make_log  # noqa: E402
from src.monitoring.report import build_report  # noqa: E402


def test_report_is_created(tmp_path):
    ref, cur = tmp_path / "ref.csv", tmp_path / "cur.csv"
    make_log(100, 0.0, 1, "2026-12-01").to_csv(ref, index=False)
    make_log(100, 1.0, 2, "2026-12-02").to_csv(cur, index=False)
    target = build_report(ref, cur, tmp_path / "out")
    assert target.stat().st_size > 0


def test_missing_column_is_rejected(tmp_path):
    bad = tmp_path / "bad.csv"
    make_log(10, 0.0, 1, "2026-12-01").drop(columns="contrast").to_csv(bad)
    with pytest.raises(ValueError, match="contrast"):
        build_report(bad, bad, tmp_path)
