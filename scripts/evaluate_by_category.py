"""Evaluate best.pt on the test split, overall and per MVTec category.

Usage: python -m scripts.evaluate_by_category DATASET_DIR OUTPUT_DIR
DATASET_DIR must contain images/test and labels/test.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import ultralytics
from ultralytics import YOLO

MODEL = "models/best.pt"
CONF = 0.25  # threshold used by the application
IOU = 0.5
GRID = 640
METRICS = ("precision", "recall", "map50", "map50_95")


def raster(polygon):
    mask = np.zeros((GRID, GRID), np.uint8)
    points = np.round(np.asarray(polygon, float) * GRID).astype(np.int32)
    if len(points) >= 3:
        cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)


def read_label(path):
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    return [np.array(r[1:], float).reshape(-1, 2) for r in rows]


def match(truths, predictions):
    """Greedy one-to-one mask matching, most confident prediction first."""
    found, true_positives = set(), 0
    for p in predictions:
        best, index = 0.0, None
        for i, t in enumerate(truths):
            if i in found:
                continue
            union = (p | t).sum()
            iou = (p & t).sum() / union if union else 0.0
            if iou > best:
                best, index = iou, i
        if best >= IOU:
            found.add(index)
            true_positives += 1
    return found, true_positives


def official(model, images, out, name):
    """Ultralytics validation, same method as the recorded test metrics."""
    listing, config = out / f"{name}.txt", out / f"{name}.yaml"
    listing.write_text("\n".join(p.as_posix() for p in images))
    config.write_text(json.dumps({
        "path": out.as_posix(), "train": listing.as_posix(),
        "val": listing.as_posix(), "names": {"0": "defect"},
    }))
    r = model.val(data=str(config), imgsz=640, batch=8, device="cpu", workers=0,
                  plots=False, verbose=False, project=str(out / "runs"),
                  name=name, exist_ok=True)
    row = {}
    for kind, m in (("box", r.box), ("mask", r.seg)):
        values = (m.mp, m.mr, m.map50, m.map)
        row.update({f"{kind}_{k}": round(float(v), 4)
                    for k, v in zip(METRICS, values)})
    return row


def size_of(area):
    if area < 0.005:
        return "small (<0.5%)"
    return "medium (0.5-2%)" if area < 0.02 else "large (>=2%)"


def main():
    data, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    images = sorted((data / "images/test").glob("*.png"))
    groups = defaultdict(list)
    for p in images:
        groups[p.stem.split("__")[0]].append(p)

    counts, sizes, types = defaultdict(Counter), defaultdict(Counter), \
        defaultdict(Counter)
    model = YOLO(MODEL)
    for p in images:
        category, defect_type = p.stem.split("__")[:2]
        polygons = read_label(data / "labels/test" / f"{p.stem}.txt")
        truths = [raster(q) for q in polygons]
        result = model.predict(str(p), conf=CONF, imgsz=640, device="cpu",
                               verbose=False)[0]
        predictions = []
        if result.masks is not None:
            order = np.argsort(-result.boxes.conf.numpy())
            predictions = [raster(result.masks.xyn[i]) for i in order]
        found, tp = match(truths, predictions)
        for key in (category, "ALL"):
            c = counts[key]
            c["images"] += 1
            c["defects"] += len(truths)
            c["found"] += len(found)
            c["predictions"] += len(predictions)
            c["true_positives"] += tp
            group = "defective" if truths else "good"
            c[group] += 1
            c[f"{group}_flagged"] += bool(predictions)
        for i, t in enumerate(truths):
            size = size_of(t.mean())
            sizes[size]["defects"] += 1
            sizes[size]["found"] += i in found
            types[f"{category}/{defect_type}"]["defects"] += 1
            types[f"{category}/{defect_type}"]["found"] += i in found

    # Fresh model for each run: validation fuses and changes the network.
    rows = []
    for name, group in [("ALL", images), *sorted(groups.items())]:
        rows.append({"category": name, **{k: counts[name][k] for k in (
            "images", "good", "defective", "defects", "found", "predictions",
            "true_positives", "defective_flagged", "good_flagged")},
            **official(YOLO(MODEL), group, out, name)})
        print(rows[-1], flush=True)

    with open(out / "test_by_category.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out / "test_by_category.json").write_text(json.dumps({
        "ultralytics": ultralytics.__version__, "conf": CONF, "mask_iou": IOU,
        "rows": rows, "sizes": sizes, "types": types}, indent=2))
    print(json.dumps(sizes, indent=1))


if __name__ == "__main__":
    main()
