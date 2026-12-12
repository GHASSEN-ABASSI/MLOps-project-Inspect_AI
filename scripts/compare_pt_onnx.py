
from pathlib import Path
import json
import csv

import cv2
import numpy as np
from ultralytics import YOLO


# =====================================================
# CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

PT_MODEL_PATH = ROOT / "models" / "best.pt"
ONNX_MODEL_PATH = ROOT / "models" / "best.onnx"

IMAGE_DIR = ROOT / "data" / "processed" / "yolo_mvtec" / "images" / "test"

OUTPUT_DIR = ROOT / "reports" / "onnx" / "comparison"
VISUAL_DIR = OUTPUT_DIR / "visualizations"

IMG_SIZE = 640
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.7

MAX_DEFECTIVE_IMAGES = 20
MAX_GOOD_IMAGES = 5

MATCH_IOU_THRESHOLD = 0.10


# =====================================================
# CALCUL DE L'IOU DES BOITES
# =====================================================

def box_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return float(intersection / union)


# =====================================================
# COMPARAISON DES MASQUES
# =====================================================

def mask_iou(mask1, mask2):

    if mask1.shape != mask2.shape:
        mask2 = cv2.resize(
            mask2.astype(np.uint8),
            (mask1.shape[1], mask1.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    mask1 = mask1.astype(bool)
    mask2 = mask2.astype(bool)

    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()

    if union == 0:
        return 1.0

    return float(intersection / union)


# =====================================================
# EXTRACTION DES RESULTATS
# =====================================================

def extract_results(result):

    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return {
            "boxes": [],
            "confidences": [],
            "classes": [],
            "masks": []
        }

    box_data = boxes.xyxy.cpu().numpy()
    confidence_data = boxes.conf.cpu().numpy()
    class_data = boxes.cls.cpu().numpy().astype(int)

    if result.masks is not None:
        masks = result.masks.data.cpu().numpy()
    else:
        masks = []

    return {
        "boxes": box_data,
        "confidences": confidence_data,
        "classes": class_data,
        "masks": masks
    }


# =====================================================
# ASSOCIATION DES DETECTIONS
# =====================================================

def match_detections(pt_results, onnx_results):

    candidates = []

    for i, pt_class in enumerate(pt_results["classes"]):
        for j, onnx_class in enumerate(onnx_results["classes"]):

            if pt_class != onnx_class:
                continue

            iou = box_iou(
                pt_results["boxes"][i],
                onnx_results["boxes"][j]
            )

            if iou >= MATCH_IOU_THRESHOLD:
                candidates.append((iou, i, j))

    candidates.sort(reverse=True)

    matched_pt = set()
    matched_onnx = set()
    matches = []

    for iou, i, j in candidates:

        if i in matched_pt or j in matched_onnx:
            continue

        matched_pt.add(i)
        matched_onnx.add(j)

        matches.append((i, j, iou))

    return matches


# =====================================================
# COMPARAISON D'UNE IMAGE
# =====================================================

def compare_image(image_path, pt_model, onnx_model):

    pt_result = pt_model.predict(
        source=str(image_path),
        imgsz=IMG_SIZE,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        device="cpu",
        verbose=False
    )[0]

    onnx_result = onnx_model.predict(
        source=str(image_path),
        imgsz=IMG_SIZE,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        device="cpu",
        verbose=False
    )[0]

    pt_data = extract_results(pt_result)
    onnx_data = extract_results(onnx_result)

    matches = match_detections(pt_data, onnx_data)

    box_ious = []
    confidence_diffs = []
    mask_ious = []

    for i, j, box_overlap in matches:

        box_ious.append(box_overlap)

        confidence_diffs.append(
            abs(
                float(pt_data["confidences"][i])
                - float(onnx_data["confidences"][j])
            )
        )

        if (
            len(pt_data["masks"]) > i
            and len(onnx_data["masks"]) > j
        ):

            overlap = mask_iou(
                pt_data["masks"][i],
                onnx_data["masks"][j]
            )

            mask_ious.append(overlap)

    pt_count = len(pt_data["boxes"])
    onnx_count = len(onnx_data["boxes"])

    # Visualisation des deux prédictions

    pt_visual = pt_result.plot()
    onnx_visual = onnx_result.plot()

    if pt_visual.shape != onnx_visual.shape:
        onnx_visual = cv2.resize(
            onnx_visual,
            (pt_visual.shape[1], pt_visual.shape[0])
        )

    combined = cv2.hconcat([pt_visual, onnx_visual])

    cv2.putText(
        combined,
        "PyTorch",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        combined,
        "ONNX",
        (pt_visual.shape[1] + 20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    visual_path = VISUAL_DIR / f"{image_path.stem}_comparison.jpg"
    cv2.imwrite(str(visual_path), combined)

    return {
        "image": image_path.name,
        "category": "good" if "__good__" in image_path.name else "defective",
        "pt_detections": pt_count,
        "onnx_detections": onnx_count,
        "matched_detections": len(matches),
        "mean_box_iou": (
            float(np.mean(box_ious)) if box_ious else None
        ),
        "mean_confidence_difference": (
            float(np.mean(confidence_diffs))
            if confidence_diffs else None
        ),
        "mean_mask_iou": (
            float(np.mean(mask_ious)) if mask_ious else None
        ),
        "visualization": str(visual_path.relative_to(ROOT))
    }


# =====================================================
# SELECTION DES IMAGES
# =====================================================

def select_images():

    image_paths = sorted(
        list(IMAGE_DIR.glob("*.png"))
        + list(IMAGE_DIR.glob("*.jpg"))
        + list(IMAGE_DIR.glob("*.jpeg"))
    )

    if not image_paths:
        raise RuntimeError("Aucune image de test trouvée.")

    defective_images = [
        p for p in image_paths
        if "__good__" not in p.name
    ]

    good_images = [
        p for p in image_paths
        if "__good__" in p.name
    ]

    if not defective_images:
        raise RuntimeError("Aucune image défectueuse trouvée.")

    if not good_images:
        raise RuntimeError("Aucune image normale trouvée.")

    defect_indices = np.linspace(
        0,
        len(defective_images) - 1,
        min(MAX_DEFECTIVE_IMAGES, len(defective_images)),
        dtype=int
    )

    good_indices = np.linspace(
        0,
        len(good_images) - 1,
        min(MAX_GOOD_IMAGES, len(good_images)),
        dtype=int
    )

    selected_images = (
        [defective_images[i] for i in defect_indices]
        + [good_images[i] for i in good_indices]
    )

    print("Images disponibles :", len(image_paths))
    print("Images défectueuses sélectionnées :", len(defect_indices))
    print("Images normales sélectionnées :", len(good_indices))
    print("Total sélectionné :", len(selected_images))

    return selected_images


# =====================================================
# PROGRAMME PRINCIPAL
# =====================================================

def main():

    print("\n========== INSPECTAI - COMPARAISON PT / ONNX ==========\n")

    for path in [PT_MODEL_PATH, ONNX_MODEL_PATH, IMAGE_DIR]:

        if not path.exists():
            raise FileNotFoundError(f"Chemin introuvable : {path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VISUAL_DIR.mkdir(parents=True, exist_ok=True)

    print("Chargement du modèle PyTorch...")
    pt_model = YOLO(str(PT_MODEL_PATH))

    print("Chargement du modèle ONNX...")
    onnx_model = YOLO(str(ONNX_MODEL_PATH))

    selected_images = select_images()

    results = []

    for index, image_path in enumerate(selected_images, 1):

        print(f"\n[{index}/{len(selected_images)}] {image_path.name}")

        try:
            result = compare_image(
                image_path,
                pt_model,
                onnx_model
            )

            results.append(result)

            print("Détections PyTorch :", result["pt_detections"])
            print("Détections ONNX :", result["onnx_detections"])
            print("Détections associées :", result["matched_detections"])
            print("IoU moyen des boîtes :", result["mean_box_iou"])
            print("Différence moyenne des scores :", result["mean_confidence_difference"])
            print("IoU moyen des masques :", result["mean_mask_iou"])
            print("Visualisation enregistrée.")

        except Exception as error:
            print("ERREUR :", error)

    # Sauvegarde JSON

    json_path = OUTPUT_DIR / "comparison_results.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    # Sauvegarde CSV

    csv_path = OUTPUT_DIR / "comparison_results.csv"

    if results:

        with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=results[0].keys()
            )

            writer.writeheader()
            writer.writerows(results)

    # Bilan global

    matched = sum(r["matched_detections"] for r in results)

    box_values = [
        r["mean_box_iou"]
        for r in results
        if r["mean_box_iou"] is not None
    ]

    mask_values = [
        r["mean_mask_iou"]
        for r in results
        if r["mean_mask_iou"] is not None
    ]

    print("\n========== BILAN FINAL ==========")
    print("Images sélectionnées :", len(selected_images))
    print("Comparaisons réussies :", len(results))
    print("Détections associées :", matched)

    print(
        "IoU global moyen des boîtes :",
        float(np.mean(box_values)) if box_values else "Non disponible"
    )

    print(
        "IoU global moyen des masques :",
        float(np.mean(mask_values)) if mask_values else "Non disponible"
    )

    print("Résultats JSON :", json_path)
    print("Résultats CSV :", csv_path)
    print("Visualisations :", VISUAL_DIR)

    if len(results) == len(selected_images):
        print("\nCOMPARAISON TERMINÉE.")
    else:
        print("\nCOMPARAISON PARTIELLE : consulter les erreurs.")


if __name__ == "__main__":
    main()
