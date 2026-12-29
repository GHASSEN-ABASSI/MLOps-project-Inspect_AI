"""Journal des prédictions et calcul de la dérive (KS, chi², PSI)."""
import csv
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import chi2_contingency, ks_2samp

NUMERICAL = [
    "brightness_mean",
    "contrast",
    "sharpness",
    "noise_level",
    "saturation_mean",
    "model_confidence",
    "anomaly_score",
]
CATEGORICAL = ["object_category", "production_line", "predicted_class"]
COLUMNS = ["timestamp", "model_version", *NUMERICAL, *CATEGORICAL]


def data_dir() -> Path:
    return Path(os.getenv("MONITORING_DIR", "data/production"))


def min_observations() -> int:
    return int(os.getenv("DRIFT_MIN_OBSERVATIONS", "200"))


def log_prediction(image_bytes: bytes, result: dict) -> None:
    """Ajoute une ligne au journal predictions.csv."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image.thumbnail((256, 256))
    gray = np.asarray(image.convert("L"), dtype=float)
    saturation = np.asarray(image.convert("HSV"), dtype=float)[:, :, 1]
    dx, dy = np.diff(gray, axis=1), np.diff(gray, axis=0)
    confidence = max((d["confidence"] for d in result["detections"]), default=0.0)
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": os.getenv("MODEL_VERSION", "1"),
        "brightness_mean": gray.mean(),
        "contrast": gray.std(),
        "sharpness": dx.var() + dy.var(),
        "noise_level": np.median(np.abs(dx)),
        "saturation_mean": saturation.mean(),
        "model_confidence": confidence,
        "anomaly_score": confidence,
        "object_category": "unknown",
        "production_line": "unknown",
        "predicted_class": "defect" if result["detections"] else "good",
    }
    path = data_dir() / "predictions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """PSI entre deux vecteurs d'effectifs."""
    e = np.clip(expected / expected.sum(), 1e-4, None)
    a = np.clip(actual / actual.sum(), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def compare(reference: list, current: list) -> dict:
    """Compare deux journaux (listes de lignes CSV)."""
    features = {}
    for name in NUMERICAL:
        ref = np.array([float(r[name]) for r in reference])
        cur = np.array([float(r[name]) for r in current])
        inner = np.quantile(ref, np.linspace(0.1, 0.9, 9))
        # Valeur répétée (ex. confiance 0) : sa propre classe, sinon PSI toujours nul
        repeated = inner[1:][np.diff(inner) == 0]
        inner = np.unique(np.concatenate((inner, np.nextafter(repeated, np.inf))))
        edges = np.concatenate(([-np.inf], inner, [np.inf]))
        value = psi(np.histogram(ref, edges)[0], np.histogram(cur, edges)[0])
        p_value = float(ks_2samp(ref, cur).pvalue)
        features[name] = {"psi": value, "p_value": p_value}
    for name in CATEGORICAL:
        ref = [r[name] for r in reference]
        cur = [r[name] for r in current]
        labels = sorted(set(ref + cur))
        table = np.array([[x.count(v) for v in labels] for x in (ref, cur)])
        p_value = float(chi2_contingency(table).pvalue) if len(labels) > 1 else 1.0
        features[name] = {"psi": psi(table[0], table[1]), "p_value": p_value}
    for item in features.values():
        item["drifted"] = item["psi"] >= 0.2
    drifted = sum(item["drifted"] for item in features.values())
    share = drifted / len(features)
    max_psi = max(item["psi"] for item in features.values())
    return {
        "drift_share": share,
        "max_psi": max_psi,
        "n_features": len(features),
        "n_drifted": drifted,
        "should_retrain": share >= 0.30 or max_psi >= 0.20,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "last_retrain_at": None,
        "features": features,
    }


def _read(name: str) -> list:
    path = data_dir() / name
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def drift_status() -> dict:
    """Calcule la dérive sur les dernières prédictions et l'enregistre."""
    minimum = min_observations()
    reference, current = _read("reference.csv"), _read("predictions.csv")[-500:]
    if len(reference) < minimum or len(current) < minimum:
        raise ValueError(
            f"Pas assez de données : référence {len(reference)}, "
            f"prédictions {len(current)}, minimum {minimum}."
        )
    status = compare(reference, current)
    (data_dir() / "drift_status.json").write_text(json.dumps(status, indent=2))
    return status
