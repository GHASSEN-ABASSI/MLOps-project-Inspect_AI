"""Remplit l'onglet Monitoring pour un ESSAI (l'API doit tourner).

python -m scripts.fill_monitoring [DOSSIER] [--normal]

Envoie 200 variantes d'images comme référence, puis 200 variantes assombries et
floues (ou normales avec --normal). Les anciens journaux sont sauvegardés.
En dessous de 200 images, le PSI signale souvent une dérive sans changement réel.
"""
import argparse
import io
import random
import time
from pathlib import Path

import requests
from PIL import Image, ImageEnhance, ImageFilter

from backend.app.monitoring import data_dir

API = "http://localhost:8000"
COUNT = 200


def send(images: list, dark: bool) -> None:
    for i in range(COUNT):
        image = Image.open(images[i % len(images)]).convert("RGB")
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.9, 1.1))
        if dark:
            image = ImageEnhance.Brightness(image).enhance(0.45)
            image = image.filter(ImageFilter.GaussianBlur(2))
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        files = {"file": ("a.png", buffer.getvalue(), "image/png")}
        requests.post(f"{API}/predict", files=files, timeout=60).raise_for_status()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", default="reports/visual_checks")
    parser.add_argument("--normal", action="store_true")
    args = parser.parse_args()
    images = [
        p for p in sorted(Path(args.folder).glob("*"))
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not images:
        raise SystemExit(f"Aucune image dans {args.folder}")
    log = data_dir() / "predictions.csv"
    reference = data_dir() / "reference.csv"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for path in (log, reference):
        if path.exists():
            path.replace(path.with_name(f"{path.stem}-{stamp}.csv"))
    random.seed(42)
    send(images, dark=False)
    if not log.exists():
        raise SystemExit("Rien journalisé : l'API lancée est-elle la nouvelle ?")
    log.replace(reference)
    random.seed(43)
    send(images, dark=not args.normal)
    response = requests.get(f"{API}/monitoring/status", timeout=30)
    if response.status_code != 200:
        raise SystemExit(f"{response.status_code} : {response.text}")
    status = response.json()
    print(f"Variables en dérive : {status['n_drifted']}/{status['n_features']}")
    print("Ouvrez l'onglet Monitoring et cliquez sur Refresh ou rechargez.")


if __name__ == "__main__":
    main()
