"""Rapport HTML Evidently : référence contre fenêtre courante (étape A4).

Lecture visuelle seulement : le calcul officiel de la dérive reste dans drift.py.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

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


def load(path: Path) -> Dataset:
    """Lit un journal CSV et vérifie que les colonnes attendues sont là."""
    frame = pd.read_csv(path)
    missing = set(NUMERICAL + CATEGORICAL) - set(frame.columns)
    if missing:
        raise ValueError(f"Colonnes absentes de {path} : {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"Aucune observation dans {path}")
    definition = DataDefinition(
        numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL
    )
    return Dataset.from_pandas(
        frame[NUMERICAL + CATEGORICAL], data_definition=definition
    )


def build_report(reference: Path, current: Path, out_dir: Path) -> Path:
    """Génère un rapport daté et renvoie son chemin."""
    snapshot = Report([DataDriftPreset()]).run(load(current), load(reference))
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    target = out_dir / f"drift-{stamp}.html"
    snapshot.save_html(str(target))
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", type=Path, default=Path("data/samples/reference.csv")
    )
    parser.add_argument(
        "--current", type=Path, default=Path("data/samples/predictions.csv")
    )
    parser.add_argument("--out", type=Path, default=Path("reports/drift"))
    args = parser.parse_args()
    print(build_report(args.reference, args.current, args.out))


if __name__ == "__main__":
    main()
