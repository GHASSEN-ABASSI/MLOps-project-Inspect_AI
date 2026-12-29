"""Show the Deep Learning results in the terminal, for the presentation.

python -m scripts.demo_dl model       network, output sizes, parameters
python -m scripts.demo_dl training    settings and history stored in best.pt
python -m scripts.demo_dl results     test results per category
python -m scripts.demo_dl threshold   0.25 against 0.10
python -m scripts.demo_dl gradcam     where the model looks

The last three read measurements saved by evaluate_by_category.py,
find_threshold.py and gradcam_analysis.py: nothing is recalculated.
"""
import csv
import json
import sys
from pathlib import Path

MODEL = "models/best.pt"
FOLDER = Path("reports/soutenance")
SETTINGS = ("model", "epochs", "imgsz", "batch", "optimizer", "lr0",
            "weight_decay", "mosaic", "close_mosaic", "freeze", "seed")
HISTORY = {"train/seg_loss": "perte train", "val/seg_loss": "perte val",
           "metrics/mAP50(B)": "mAP50 boîtes", "metrics/mAP50(M)": "mAP50 masques"}


def show_model():
    import torch
    from ultralytics import YOLO

    network = YOLO(MODEL).model.eval()
    for i, layer in enumerate(network.model):
        part = "backbone" if i <= 10 else "neck" if i <= 22 else "head"
        size = sum(p.numel() for p in layer.parameters())
        print(f"{i:3}  {part:9} {type(layer).__name__:10} {size:>9,}")
    with torch.no_grad():
        candidates, prototypes = network(torch.zeros(1, 3, 640, 640))[0]
    print(f"\nParamètres : {sum(p.numel() for p in network.parameters()):,}")
    print(f"Candidats  : {tuple(candidates.shape)}  = 4 boîte + 1 score + 32 coeff.")
    print(f"Prototypes : {tuple(prototypes.shape)}")


def show_training():
    import torch

    # best.pt is our own file: loading it can run code, so never do this
    # with a file from an unknown source.
    saved = torch.load(MODEL, map_location="cpu", weights_only=False)
    for key in SETTINGS:
        print(f"{key:14} {saved['train_args'].get(key)}")
    history = saved["train_results"]
    print("\népoque  " + "  ".join(f"{name:>13}" for name in HISTORY.values()))
    for epoch in (1, 10, 20, 25, 30, 40, 46, 50):
        values = (history[key][epoch - 1] for key in HISTORY)
        print(f"{epoch:6}  " + "  ".join(f"{float(v):13.3f}" for v in values))


def show_results():
    with open(FOLDER / "resultats_par_categorie.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: (r["category"] != "ALL",
                             -int(r["found"]) / int(r["defects"])))
    print("catégorie     trouvés/défauts          mAP50 boîtes  mAP50 masques")
    for r in rows:
        share = int(r["found"]) / int(r["defects"])
        print(f"{r['category']:12} {r['found']:>4}/{r['defects']:<4} {share:5.0%} "
              f"{'#' * round(10 * share):10} {float(r['box_map50']):8.2f} "
              f"{float(r['mask_map50']):13.2f}")


def show_threshold():
    from scripts.find_threshold import measure

    for split in ("validation", "test"):
        path = FOLDER / f"demo/predictions_{split}.json"
        rows = json.loads(path.read_text())
        print(f"\n{split} : {len(rows)} images")
        for t in (0.25, 0.10, 0.09):
            m = measure(rows, t)
            print(f"  seuil {t:.2f} | pièces signalées {m['flagged']:3}/"
                  f"{m['defective']} ({m['flagged'] / m['defective']:.0%}) | "
                  f"fausses alertes {m['false_alarms']}/{m['good']} | "
                  f"masques corrects {m['found']}/{m['predictions']} "
                  f"({m['found'] / m['predictions']:.0%})")


def show_gradcam():
    rows = json.loads((FOLDER / "demo/gradcam_test.json").read_text())
    groups = {"toutes": rows,
              "signalées": [r for r in rows if r["score"] >= 0.25],
              "non signalées": [r for r in rows if r["score"] < 0.25],
              "vis": [r for r in rows if r["image"].startswith("screw")]}
    print("pièces défectueuses   point chaud sur le défaut   au hasard")
    for name, g in groups.items():
        hits = sum(r["hit"] for r in g)
        chance = sum(r["chance"] for r in g) / len(g)
        print(f"{name:14} {len(g):4} {hits:16} ({hits / len(g):.0%}) {chance:15.0%}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    show = {"model": show_model, "training": show_training,
            "results": show_results, "threshold": show_threshold,
            "gradcam": show_gradcam}
    if len(sys.argv) != 2 or sys.argv[1] not in show:
        raise SystemExit(__doc__)
    show[sys.argv[1]]()
