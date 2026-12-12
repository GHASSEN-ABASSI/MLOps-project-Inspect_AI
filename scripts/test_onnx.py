
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best.onnx"
IMAGE_DIR = ROOT / "data" / "processed" / "yolo_mvtec" / "images" / "test"
OUTPUT_DIR = ROOT / "reports" / "onnx"

IMG_SIZE = 640
MAX_IMAGES = 5


def preprocess(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Image illisible : {image_path}")

    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32) / 255.0
    image = np.transpose(image, (2, 0, 1))
    image = np.expand_dims(image, axis=0)

    return image


def main():
    print("========== INSPECTAI - TEST ONNX ==========")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"]
    )

    print("Modèle ONNX chargé avec succès.")
    print("Providers :", session.get_providers())

    input_info = session.get_inputs()[0]
    output_info = session.get_outputs()

    print("Entrée :", input_info.name, input_info.shape)

    for output in output_info:
        print("Sortie :", output.name, output.shape)

    images = sorted(IMAGE_DIR.glob("*.png"))[:MAX_IMAGES]

    if not images:
        images = sorted(IMAGE_DIR.glob("*.jpg"))[:MAX_IMAGES]

    if not images:
        raise RuntimeError("Aucune image trouvée.")

    success = 0

    for index, image_path in enumerate(images, 1):
        print(f"\n[{index}/{len(images)}] {image_path.name}")

        input_tensor = preprocess(image_path)

        outputs = session.run(
            None,
            {input_info.name: input_tensor}
        )

        for i, output in enumerate(outputs):
            print(
                f"Sortie {i} : shape={output.shape}, "
                f"valeurs finies={np.isfinite(output).all()}"
            )

        success += 1

    print("\n========== RÉSULTAT ==========")
    print("Images testées :", success)
    print("Test ONNX :", "RÉUSSI" if success == len(images) else "ÉCHEC")


if __name__ == "__main__":
    main()
