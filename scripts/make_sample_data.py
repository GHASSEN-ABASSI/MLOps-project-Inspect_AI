"""Génère des données FICTIVES (contrats C2 et C3) pour développer sans production."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("data/samples")


def make_log(n: int, drift: float, seed: int, start: str) -> pd.DataFrame:
    """Journal simulé ; drift=0 pour la référence, 1 pour une dérive forte."""
    rng = np.random.default_rng(seed)
    confidence = rng.beta(8 - 4 * drift, 2 + 2 * drift, n)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(start, periods=n, freq="10min"),
            "model_version": "1",
            "object_category": rng.choice(["bottle", "cable", "screw"], n),
            "production_line": rng.choice(["L1", "L2"], n),
            "brightness_mean": rng.normal(128 - 35 * drift, 15, n),
            "contrast": rng.normal(50, 8, n),
            "sharpness": rng.normal(100 - 30 * drift, 15, n),
            "noise_level": rng.normal(5 + 4 * drift, 1, n),
            "saturation_mean": rng.normal(80, 10, n),
            "model_confidence": confidence,
            "anomaly_score": 1 - confidence,
            "predicted_class": rng.choice(
                ["good", "defect"], n, p=[0.8 - 0.3 * drift, 0.2 + 0.3 * drift]
            ),
        }
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    make_log(500, 0.0, 42, "2026-12-01").to_csv(OUT / "reference.csv", index=False)
    make_log(300, 1.0, 43, "2026-12-20").to_csv(OUT / "predictions.csv", index=False)
    status = {
        "drift_share": 0.42,
        "max_psi": 0.31,
        "n_features": 12,
        "n_drifted": 5,
        "should_retrain": True,
        "generated_at": "2026-12-27T02:00:00Z",
        "last_retrain_at": None,
        "features": {
            "brightness_mean": {"psi": 0.31, "drifted": True},
            "sharpness": {"psi": 0.27, "drifted": True},
            "contrast": {"psi": 0.02, "drifted": False},
        },
    }
    (OUT / "drift_status.json").write_text(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
