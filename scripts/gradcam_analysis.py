"""Measure how often Grad-CAM points at the annotated defect.

Usage:
  python -m scripts.gradcam_analysis measure DATASET_DIR OUT.json [K N]
  python -m scripts.gradcam_analysis report OUT.json[,...]

Same layer and target as gradcam_yolo.py, on every defective test image.
"Pointing": the hottest point is on a defect, with a 15-pixel margin.
"Chance": the score that a random point would get (area of that zone).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from scripts.evaluate_by_category import CONF, MODEL, raster, read_label

LAYER, SIZE, MARGIN = 16, 640, 15


def grad_cam(network, image):
    """Return the heat map and the best defect score."""
    saved = {}

    def keep(module, inputs, output):
        saved["maps"] = output

    handle = network.model[LAYER].register_forward_hook(keep)
    try:
        x = torch.from_numpy(image.transpose(2, 0, 1)[None]).requires_grad_()
        score = network(x)[0][0][0, 4].max()
        gradient = torch.autograd.grad(score, saved["maps"])[0]
    finally:
        handle.remove()
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    heat = torch.relu((weights * saved["maps"]).sum(1))[0].detach().numpy()
    return cv2.resize(heat, (SIZE, SIZE)), float(score.detach())


def measure(data, out, part=0, parts=1):
    network = YOLO(MODEL).model.eval().requires_grad_(True)
    kernel = np.ones((2 * MARGIN + 1,) * 2, np.uint8)
    rows = []
    images = [p for p in sorted((Path(data) / "images/test").glob("*.png"))
              if "__good__" not in p.stem]
    for p in images[part::parts]:
        image = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        image = np.float32(cv2.resize(image, (SIZE, SIZE))) / 255
        heat, score = grad_cam(network, image)
        polygons = read_label(Path(data) / "labels/test" / f"{p.stem}.txt")
        zone = np.any([raster(q) for q in polygons], axis=0)
        zone = cv2.dilate(zone.astype(np.uint8), kernel).astype(bool)
        y, x = np.unravel_index(heat.argmax(), heat.shape)
        rows.append({
            "image": p.stem, "score": score, "hit": bool(zone[y, x]),
            "chance": float(zone.mean()), "empty": bool(heat.max() == 0),
            "heat_inside": float(heat[zone].sum() / max(heat.sum(), 1e-12)),
        })
    Path(out).write_text(json.dumps(rows))


def report(names):
    rows = [r for n in names.split(",") for r in json.loads(Path(n).read_text())]
    groups = defaultdict(list)
    for r in rows:
        groups["ALL"].append(r)
        groups["score >= 0.25" if r["score"] >= CONF else "score < 0.25"].append(r)
        groups[r["image"].split("__")[0]].append(r)
    for name, g in groups.items():
        hits = sum(r["hit"] for r in g)
        print(f"{name:14} n={len(g):3} pointing={hits:3} ({hits / len(g):.0%}) "
              f"chance={np.mean([r['chance'] for r in g]):.0%} "
              f"heat_inside={np.mean([r['heat_inside'] for r in g]):.0%} "
              f"empty={sum(r['empty'] for r in g)}")


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure(*sys.argv[2:4], *map(int, sys.argv[4:6]))
    else:
        report(sys.argv[2])
