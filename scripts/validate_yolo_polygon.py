
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Chemins
root = Path("data/raw/mvtec_anomaly_detection")

image_path = root / "capsule/test/crack/000.png"

annotation_path = Path(
    "data/processed/yolo_test/capsule_crack/labels/000.txt"
)

# 2. Charger l'image
image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Image not found")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

height, width = image.shape[:2]

# 3. Lire l'annotation YOLO
lines = annotation_path.read_text(
    encoding="utf-8"
).strip().splitlines()

if not lines or lines == [""]:
    raise ValueError("No polygon annotation found")

# 4. Reconstruire les polygones
overlay = image.copy()
polygon_count = 0

for line in lines:

    values = line.split()

    class_id = int(values[0])
    coordinates = list(map(float, values[1:]))

    if class_id != 0:
        raise ValueError("Unexpected class ID")

    if len(coordinates) < 6 or len(coordinates) % 2 != 0:
        raise ValueError("Invalid polygon coordinates")

    if not all(0 <= value <= 1 for value in coordinates):
        raise ValueError("Coordinates outside [0, 1]")

    points = np.array(coordinates).reshape(-1, 2)

    # Reconvertir en pixels
    points[:, 0] *= width
    points[:, 1] *= height

    points = points.astype(np.int32)

    # Dessiner le polygone
    cv2.polylines(
        overlay,
        [points],
        isClosed=True,
        color=(255, 0, 0),
        thickness=2
    )

    polygon_count += 1

# 5. Afficher
plt.figure(figsize=(9, 9))
plt.imshow(overlay)
plt.title("YOLO11-Seg polygon validation")
plt.axis("off")
plt.show()

print("========== VALIDATION ==========")
print("Image dimensions:", width, "x", height)
print("Polygons displayed:", polygon_count)
print("Coordinates: valid")
