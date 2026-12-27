
import time
from pathlib import Path
from io import BytesIO

from PIL import Image
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
if not MODEL_PATH.exists():
    MODEL_PATH = MODEL_PATH.with_suffix(".onnx")


class InspectAIInference:

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Modèle introuvable : {MODEL_PATH}"
            )

        self.model = YOLO(str(MODEL_PATH))

    def predict(self, image_bytes: bytes, confidence: float = 0.25):
        image = Image.open(BytesIO(image_bytes)).convert("RGB")

        start = time.perf_counter()
        results = self.model.predict(
            source=image,
            conf=confidence,
            verbose=False
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        result = results[0]
        detections = []

        if result.boxes is not None:
            for index, box in enumerate(result.boxes):
                class_id = int(box.cls.item())
                score = float(box.conf.item())
                coordinates = box.xyxy[0].tolist()

                polygon = []

                if result.masks is not None and index < len(result.masks.xy):
                    polygon = [
                        [float(x), float(y)]
                        for x, y in result.masks.xy[index]
                    ]

                detections.append({
                    "class_id": class_id,
                    "class_name": self.model.names[class_id],
                    "confidence": score,
                    "box": coordinates,
                    "polygon": polygon
                })

        return {
            "image_width": image.width,
            "image_height": image.height,
            "number_of_detections": len(detections),
            "detections": detections,
            "latency": latency_ms
        }

    def predict_annotated(
        self,
        image_bytes: bytes,
        confidence: float = 0.25
    ):
        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        results = self.model.predict(
            source=image,
            conf=confidence,
            verbose=False
        )

        # YOLO generates the annotated image with boxes and masks
        annotated = results[0].plot()

        # Convert BGR (YOLO output) to RGB (PIL format)
        annotated_rgb = annotated[:, :, ::-1]

        output = BytesIO()

        Image.fromarray(annotated_rgb).save(
            output,
            format="PNG"
        )

        output.seek(0)

        return output.getvalue()


inspector = InspectAIInference()
