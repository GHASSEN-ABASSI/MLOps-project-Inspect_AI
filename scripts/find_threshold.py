"""Choose the confidence threshold on validation, then check it on test.

Usage:
  python -m scripts.find_threshold predict DATASET_DIR SPLIT OUT.json [K N]
  python -m scripts.find_threshold report VAL.json[,...] TEST.json[,...]

K N processes only part K of N, so that parts can run in parallel.
Rule, fixed before looking at the results: keep the threshold that flags the
most defective parts while at most 1% of good validation parts are flagged.
If several thresholds tie, keep the highest one.
"""
import json
import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from scripts.evaluate_by_category import MODEL, match, raster, read_label

FLOOR = 0.01
MAX_FALSE_ALARMS = 0.01
THRESHOLDS = [round(0.01 * i, 2) for i in range(1, 61)]


def predict(data, split, out, part=0, parts=1):
    model, rows = YOLO(MODEL), []
    images = sorted((Path(data) / "images" / split).glob("*.png"))
    for p in images[part::parts]:
        label = Path(data) / "labels" / split / f"{p.stem}.txt"
        truths = [raster(q) for q in read_label(label)]
        r = model.predict(str(p), conf=FLOOR, imgsz=640, device="cpu",
                          verbose=False)[0]
        scores = r.boxes.conf.numpy()
        order = np.argsort(-scores)
        masks = []
        if truths and r.masks is not None:
            masks = [raster(r.masks.xyn[i]) for i in order]
        scores = [float(scores[i]) for i in order]
        # Matching is greedy by confidence, so each prefix is one threshold.
        hits = [match(truths, masks[:i + 1])[1] for i in range(len(masks))]
        rows.append({"image": p.stem, "defects": len(truths),
                     "scores": scores, "hits": hits})
    Path(out).write_text(json.dumps(rows))


def measure(rows, t):
    m = dict(threshold=t, defective=0, flagged=0, good=0, false_alarms=0,
             defects=0, found=0, predictions=0)
    for r in rows:
        n = sum(s >= t for s in r["scores"])
        m["predictions"] += n
        m["defects"] += r["defects"]
        if r["defects"]:
            m["defective"] += 1
            m["flagged"] += n > 0
            m["found"] += r["hits"][n - 1] if n else 0
        else:
            m["good"] += 1
            m["false_alarms"] += n > 0
    m["f1"] = round(2 * m["found"] / (m["predictions"] + m["defects"]), 4)
    return m


def load(names):
    return [r for n in names.split(",") for r in json.loads(Path(n).read_text())]


def report(val_files, test_files):
    val, test = load(val_files), load(test_files)
    curve = [measure(val, t) for t in THRESHOLDS]
    allowed = [m for m in curve
               if m["false_alarms"] <= MAX_FALSE_ALARMS * m["good"]]
    chosen = max(allowed, key=lambda m: (m["flagged"], m["threshold"]))
    best_f1 = max(curve, key=lambda m: m["f1"])
    print("Chosen on validation:", chosen)
    print("Best defect F1 on validation:", best_f1)
    shown = {0.03, 0.05, 0.1, 0.15, 0.2, 0.25, chosen["threshold"],
             best_f1["threshold"]}
    for name, rows in (("validation", val), ("test", test)):
        print(name, len(rows), "images")
        for t in sorted(shown):
            print(" ", measure(rows, t))


if __name__ == "__main__":
    if sys.argv[1] == "predict":
        predict(*sys.argv[2:5], *map(int, sys.argv[5:7]))
    else:
        report(*sys.argv[2:4])
