
from pathlib import Path
import cv2

DATASET = Path("data/processed/yolo_mvtec")
OUTPUT = Path("reports/visual_checks")
OUTPUT.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]

def draw_annotations(image_path, label_path, output_path):
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Cannot read image: {image_path}")
        return

    height, width = image.shape[:2]
    content = label_path.read_text(encoding="utf-8").strip()

    polygon_count = 0

    if content:
        for line in content.splitlines():
            values = [float(x) for x in line.split()]
            coordinates = values[1:]

            points = []

            for i in range(0, len(coordinates), 2):
                x = int(coordinates[i] * width)
                y = int(coordinates[i + 1] * height)
                points.append([x, y])

            if len(points) >= 3:
                points = points
                cv2.polylines(
                    image,
                    [__import__("numpy").array(points, dtype="int32")],
                    True,
                    (0, 255, 0),
                    2
                )
                polygon_count += 1

    status = "DEFECT" if content else "NORMAL"

    cv2.putText(
        image,
        status,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255) if content else (255, 0, 0),
        2
    )

    cv2.imwrite(str(output_path), image)

    print(f"Saved: {output_path}")
    print(f"Status: {status} | Polygons: {polygon_count}")


for split in SPLITS:
    image_dir = DATASET / "images" / split
    label_dir = DATASET / "labels" / split

    labels = sorted(label_dir.glob("*.txt"))

    positive = []
    negative = []

    for label in labels:
        if label.read_text(encoding="utf-8").strip():
            positive.append(label)
        else:
            negative.append(label)

    samples = []

    if positive:
        samples.append(positive[0])

    if negative:
        samples.append(negative[0])

    for label_path in samples:
        image_path = image_dir / (label_path.stem + ".png")

        if not image_path.exists():
            for extension in [".jpg", ".jpeg", ".bmp"]:
                candidate = image_dir / (label_path.stem + extension)
                if candidate.exists():
                    image_path = candidate
                    break

        if not image_path.exists():
            print(f"Image missing: {label_path.stem}")
            continue

        output_path = OUTPUT / f"{split}_{label_path.stem}.jpg"

        draw_annotations(image_path, label_path, output_path)

print("\nVisual inspection images generated.")
