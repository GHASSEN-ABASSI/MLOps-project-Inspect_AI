
from pathlib import Path
import random
import shutil
import cv2
import yaml

# =====================================================
# 1. CONFIGURATION
# =====================================================

ROOT = Path("data/raw/mvtec_anomaly_detection")
OUTPUT = Path("data/processed/yolo_mvtec")

SEED = 42
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
MIN_CONTOUR_AREA = 5

random.seed(SEED)


# =====================================================
# 2. CREATION DES DOSSIERS YOLO
# =====================================================

for split in ["train", "val", "test"]:
    (OUTPUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUTPUT / "labels" / split).mkdir(parents=True, exist_ok=True)


# =====================================================
# 3. CONVERSION MASQUE -> POLYGONES YOLO
# =====================================================

def mask_to_yolo(mask_path):

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise ValueError(f"Cannot read mask: {mask_path}")

    height, width = mask.shape

    _, binary_mask = cv2.threshold(
        mask, 0, 255, cv2.THRESH_BINARY
    )

    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    annotations = []

    for contour in contours:

        if cv2.contourArea(contour) < MIN_CONTOUR_AREA:
            continue

        epsilon = 0.002 * cv2.arcLength(contour, True)

        polygon = cv2.approxPolyDP(
            contour, epsilon, True
        )

        if len(polygon) < 3:
            continue

        coordinates = []

        for point in polygon:
            x, y = point[0]

            x_norm = min(max(x / width, 0.0), 1.0)
            y_norm = min(max(y / height, 0.0), 1.0)

            coordinates.extend([x_norm, y_norm])

        line = "0 " + " ".join(
            f"{value:.6f}" for value in coordinates
        )

        annotations.append(line)

    return annotations


# =====================================================
# 4. PREPARATION DES FICHIERS
# =====================================================

def save_sample(image_path, mask_path, category,
                defect_type, split):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    # Vérifier les dimensions du masque
    if mask_path is not None:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise ValueError(f"Cannot read mask: {mask_path}")

        if mask.shape != image.shape[:2]:
            raise ValueError(
                f"Dimension mismatch: {image_path}"
            )

        annotations = mask_to_yolo(mask_path)

    else:
        # Image normale : aucune anomalie
        annotations = []

    # Nom unique pour éviter les collisions
    filename = (
        f"{category}__{defect_type}__{image_path.stem}"
    )

    image_output = (
        OUTPUT / "images" / split /
        f"{filename}{image_path.suffix.lower()}"
    )

    label_output = (
        OUTPUT / "labels" / split /
        f"{filename}.txt"
    )

    shutil.copy2(image_path, image_output)

    label_output.write_text(
        "\n".join(annotations),
        encoding="utf-8"
    )

    return len(annotations)


# =====================================================
# 5. SEPARATION DES DONNEES
# =====================================================

def split_defect_images(images):

    images = sorted(images)
    random.shuffle(images)

    n = len(images)

    if n == 0:
        return {"train": [], "val": [], "test": []}

    if n == 1:
        return {"train": images, "val": [], "test": []}

    if n == 2:
        return {
            "train": images[:1],
            "val": [],
            "test": images[1:]
        }

    n_train = max(1, int(n * 0.70))
    n_val = max(1, int(n * 0.15))

    # Garantir au moins un élément dans test
    if n_train + n_val >= n:
        n_train = n - 2
        n_val = 1

    return {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:]
    }


# =====================================================
# 6. PARCOURS DES 15 CATEGORIES
# =====================================================

stats = {
    split: {
        "images": 0,
        "polygons": 0,
        "errors": 0
    }
    for split in ["train", "val", "test"]
}

errors = []

categories = sorted(
    p for p in ROOT.iterdir() if p.is_dir()
)

print("========== MVTec YOLO CONVERSION ==========")
print("Categories:", len(categories))

for category_dir in categories:

    category = category_dir.name

    print(f"\nProcessing category: {category}")

    test_dir = category_dir / "test"
    gt_dir = category_dir / "ground_truth"

    # ---------------------------------------------
    # A. Images normales train/good
    # ---------------------------------------------

    train_good_dir = category_dir / "train" / "good"

    if train_good_dir.exists():

        normal_images = sorted(
            p for p in train_good_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        )

        random.shuffle(normal_images)

        # 85% train, 15% validation
        cut = int(len(normal_images) * 0.85)

        normal_splits = {
            "train": normal_images[:cut],
            "val": normal_images[cut:]
        }

        for split, images in normal_splits.items():

            for image_path in images:
                try:
                    save_sample(
                        image_path, None, category,
                        "good", split
                    )

                    stats[split]["images"] += 1

                except Exception as error:
                    errors.append(str(error))
                    stats[split]["errors"] += 1

    # ---------------------------------------------
    # B. Images normales test/good
    # ---------------------------------------------

    test_good_dir = test_dir / "good"

    if test_good_dir.exists():

        for image_path in sorted(test_good_dir.iterdir()):

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            try:
                save_sample(
                    image_path, None, category,
                    "good", "test"
                )

                stats["test"]["images"] += 1

            except Exception as error:
                errors.append(str(error))
                stats["test"]["errors"] += 1

    # ---------------------------------------------
    # C. Images défectueuses
    # ---------------------------------------------

    if not test_dir.exists():
        continue

    defect_dirs = sorted(
        p for p in test_dir.iterdir()
        if p.is_dir() and p.name != "good"
    )

    for defect_dir in defect_dirs:

        defect_type = defect_dir.name

        mask_dir = gt_dir / defect_type

        defect_images = sorted(
            p for p in defect_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        )

        splits = split_defect_images(defect_images)

        for split, images in splits.items():

            for image_path in images:

                mask_path = (
                    mask_dir / f"{image_path.stem}_mask.png"
                )

                if not mask_path.exists():
                    errors.append(
                        f"Missing mask: {mask_path}"
                    )
                    stats[split]["errors"] += 1
                    continue

                try:
                    polygon_count = save_sample(
                        image_path,
                        mask_path,
                        category,
                        defect_type,
                        split
                    )

                    stats[split]["images"] += 1
                    stats[split]["polygons"] += polygon_count

                except Exception as error:
                    errors.append(str(error))
                    stats[split]["errors"] += 1


# =====================================================
# 7. GENERATION DE dataset.yaml
# =====================================================

yaml_content = {
    "path": OUTPUT.resolve().as_posix(),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": {
        0: "defect"
    }
}

with open(OUTPUT / "dataset.yaml", "w", encoding="utf-8") as file:
    yaml.safe_dump(
        yaml_content,
        file,
        sort_keys=False,
        allow_unicode=True
    )


# =====================================================
# 8. RAPPORT FINAL
# =====================================================

print("\n========== CONVERSION SUMMARY ==========")

for split, values in stats.items():

    print(f"\n{split.upper()}")
    print("Images:", values["images"])
    print("Polygons:", values["polygons"])
    print("Errors:", values["errors"])

print("\nTotal categories:", len(categories))
print("Total errors:", len(errors))
print("Dataset YAML:", OUTPUT / "dataset.yaml")

if errors:
    print("\n========== ERRORS ==========")
    for error in errors[:30]:
        print(error)

print("\n========== CONVERSION FINISHED ==========")
