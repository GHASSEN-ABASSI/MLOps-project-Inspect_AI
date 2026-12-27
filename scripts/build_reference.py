"""Construit reference.csv en envoyant des images normales à l'API.

python -m scripts.build_reference DOSSIER_IMAGES
"""
import sys
from pathlib import Path

import requests

from backend.app.monitoring import data_dir

API = "http://localhost:8000/predict"


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    log = data_dir() / "predictions.csv"
    if log.exists():
        raise SystemExit(f"{log} existe déjà : renommez-le d'abord.")
    images = [
        p for p in Path(sys.argv[1]).rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    for path in images:
        kind = "png" if path.suffix.lower() == ".png" else "jpeg"
        with path.open("rb") as file:
            files = {"file": (path.name, file, f"image/{kind}")}
            requests.post(API, files=files, timeout=60).raise_for_status()
    if not log.exists():
        raise SystemExit("Aucune prédiction journalisée.")
    log.replace(data_dir() / "reference.csv")
    print(f"Référence créée avec {len(images)} images.")


if __name__ == "__main__":
    main()
