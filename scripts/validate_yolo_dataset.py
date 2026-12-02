
from pathlib import Path
import yaml

DATASET = Path("data/processed/yolo_mvtec")
SPLITS = ["train", "val", "test"]

total_images = 0
total_polygons = 0
total_errors = 0

print("========== YOLO DATASET VALIDATION ==========")

# 1. Vérifier le fichier YAML
yaml_path = DATASET / "dataset.yaml"

if not yaml_path.exists():
    raise FileNotFoundError(f"Dataset YAML introuvable : {yaml_path}")

with open(yaml_path, "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

print("\nYAML loaded successfully")
print("Classes:", config.get("names"))

# 2. Vérifier chaque ensemble
for split in SPLITS:
    print(f"\nChecking: {split.upper()}")

    image_dir = DATASET / "images" / split
    label_dir = DATASET / "labels" / split

    if not image_dir.exists() or not label_dir.exists():
        print("ERROR: Missing image or label directory")
        total_errors += 1
        continue

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
    ]

    split_polygons = 0
    split_errors = 0
    empty_labels = 0

    for image_path in images:
        label_path = label_dir / (image_path.stem + ".txt")

        # Vérifier le fichier d'annotation
        if not label_path.exists():
            print(f"Missing label: {image_path.name}")
            split_errors += 1
            continue

        content = label_path.read_text(encoding="utf-8").strip()

        # Une annotation vide est autorisée pour une image normale
        if not content:
            empty_labels += 1
            continue

        for line_number, line in enumerate(content.splitlines(), 1):
            try:
                values = [float(x) for x in line.split()]

                # ID de classe + au moins 3 points (6 coordonnées)
                if len(values) < 7:
                    raise ValueError("Not enough polygon coordinates")

                class_id = int(values[0])

                if class_id != 0:
                    raise ValueError("Unexpected class ID")

                coords = values[1:]

                if len(coords) % 2 != 0:
                    raise ValueError("Odd number of coordinates")

                if not all(0 <= x <= 1 for x in coords):
                    raise ValueError("Coordinates outside [0, 1]")

                split_polygons += 1

            except Exception as error:
                print(
                    f"Invalid annotation: {label_path.name}, "
                    f"line {line_number}: {error}"
                )
                split_errors += 1

    print("Images:", len(images))
    print("Polygons:", split_polygons)
    print("Empty labels:", empty_labels)
    print("Errors:", split_errors)

    total_images += len(images)
    total_polygons += split_polygons
    total_errors += split_errors

# 3. Résultat global
print("\n========== FINAL VALIDATION ==========")
print("Total images:", total_images)
print("Total polygons:", total_polygons)
print("Total errors:", total_errors)

if total_errors == 0:
    print("\nSUCCESS: Dataset structure and annotations passed validation.")
else:
    print("\nWARNING: Some problems must be corrected.")
