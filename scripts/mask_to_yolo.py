
from pathlib import Path
import cv2

# 1. Chemins des fichiers
root = Path("data/raw/mvtec_anomaly_detection")

image_path = root / "capsule/test/crack/000.png"
mask_path = root / "capsule/ground_truth/crack/000_mask.png"

output_path = Path("data/processed/yolo_test/capsule_crack/labels/000.txt")

# 2. Charger le masque
mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

if mask is None:
    raise FileNotFoundError(f"Mask not found: {mask_path}")

# 3. Récupérer les dimensions
height, width = mask.shape

# 4. Transformer le masque en image binaire
_, binary_mask = cv2.threshold(
    mask, 0, 255, cv2.THRESH_BINARY
)

# 5. Détecter les contours externes
contours, _ = cv2.findContours(
    binary_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# 6. Préparer les annotations YOLO
annotations = []

for contour in contours:

    # Ignorer les très petites zones
    if cv2.contourArea(contour) < 5:
        continue

    # Simplifier le contour
    epsilon = 0.002 * cv2.arcLength(contour, True)
    polygon = cv2.approxPolyDP(contour, epsilon, True)

    if len(polygon) < 3:
        continue

    coordinates = []

    for point in polygon:
        x, y = point[0]

        # Normalisation entre 0 et 1
        x_norm = x / width
        y_norm = y / height

        coordinates.extend([x_norm, y_norm])

    # Classe 0 = defect
    line = "0 " + " ".join(
        f"{value:.6f}" for value in coordinates
    )

    annotations.append(line)

# 7. Enregistrer le fichier YOLO
output_path.parent.mkdir(parents=True, exist_ok=True)

output_path.write_text(
    "\n".join(annotations),
    encoding="utf-8"
)

# 8. Afficher le bilan
print("========== MASK TO YOLO ==========")
print("Image:", image_path)
print("Mask:", mask_path)
print("Dimensions:", width, "x", height)
print("Contours detected:", len(contours))
print("Polygons generated:", len(annotations))
print("Output:", output_path)

print("\nGenerated annotations:")

for annotation in annotations:
    print(annotation)
