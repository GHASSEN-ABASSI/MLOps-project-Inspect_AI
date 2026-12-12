
from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics import YOLO
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "best.pt"

IMAGE_DIR = (
    ROOT / "data" / "processed" / "yolo_mvtec" / "images" / "test"
)

OUTPUT_DIR = ROOT / "reports" / "gradcam"

IMG_SIZE = 640
CLASS_INDEX = 0
MAX_IMAGES = 20

TARGET_LAYER_INDEX = 16

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. WRAPPER YOLO11-SEG
# ============================================================


class YOLOSegmentationWrapper(torch.nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):

        # Réactiver explicitement le calcul des gradients
        with torch.inference_mode(False), torch.enable_grad():

            x = x.requires_grad_(True)

            output = self.model(x)

            # Sortie YOLO11-Seg :
            # ((predictions, prototypes), auxiliary_dict)
            predictions = output[0][0]

            return predictions


# ============================================================
# 3. CIBLE GRAD-CAM : CLASSE DEFECT
# ============================================================

class DefectTarget:

    def __init__(self, class_index=0):
        self.class_index = class_index

    def __call__(self, model_output):

        # 4 coordonnées de bounding box
        # puis les scores de classe
        class_channel = 4 + self.class_index

        if model_output.ndim == 3:
            scores = model_output[0, class_channel, :]
        else:
            scores = model_output[class_channel, :]

        return scores.max()


# ============================================================
# 4. CHARGEMENT DU MODÈLE
# ============================================================

def load_model():

    print("Chargement du modèle YOLO11n-Seg...", flush=True)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}"
        )

    yolo = YOLO(str(MODEL_PATH))

    base_model = yolo.model
    base_model.eval()
    base_model.requires_grad_(True)

    device = next(base_model.parameters()).device

    print(f"Modèle chargé : {MODEL_PATH}")
    print(f"Device : {device}")
    print(f"Couche cible : {TARGET_LAYER_INDEX}")

    return base_model, device


# ============================================================
# 5. CHARGEMENT DES IMAGES
# ============================================================

def load_images():

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Dossier d'images introuvable : {IMAGE_DIR}"
        )

    extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp"
    }

    images = sorted(
        path
        for path in IMAGE_DIR.rglob("*")
        if path.suffix.lower() in extensions
    )

    if not images:
        raise FileNotFoundError(
            f"Aucune image trouvée dans : {IMAGE_DIR}"
        )

    print(f"Nombre total d'images : {len(images)}")

    return images[:MAX_IMAGES]


# ============================================================
# 6. PRÉPARATION D'UNE IMAGE
# ============================================================

def preprocess_image(image_path, device):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Impossible de lire l'image : {image_path}"
        )

    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    rgb_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    rgb_float = np.float32(rgb_image) / 255.0

    input_tensor = torch.from_numpy(
        rgb_float.transpose(2, 0, 1)
    ).unsqueeze(0).float().to(device)

    return rgb_float, input_tensor


# ============================================================
# 7. GÉNÉRATION GRAD-CAM
# ============================================================

def generate_gradcam(
    cam,
    image_path,
    device,
    targets,
    index,
    total
):

    print(
        f"\n[{index}/{total}] Traitement : {image_path.name}",
        flush=True
    )

    try:

        rgb_float, input_tensor = preprocess_image(
            image_path,
            device
        )

        grayscale_cam = cam(
            input_tensor=input_tensor,
            targets=targets
        )[0]

        visualization = show_cam_on_image(
            rgb_float,
            grayscale_cam,
            use_rgb=True
        )

        output_path = (
            OUTPUT_DIR /
            f"{image_path.stem}_gradcam.jpg"
        )

        success = cv2.imwrite(
            str(output_path),
            cv2.cvtColor(
                visualization,
                cv2.COLOR_RGB2BGR
            )
        )

        if not success:
            raise IOError(
                f"Échec de sauvegarde : {output_path}"
            )

        print(
            f"Image enregistrée : {output_path.name}",
            flush=True
        )

    except Exception as error:

        print(
            f"ERREUR sur {image_path.name} : {error}",
            flush=True
        )


# ============================================================
# 8. FONCTION PRINCIPALE
# ============================================================

def main():

    print("\n========== INSPECTAI - GRAD-CAM ==========\n")

    base_model, device = load_model()

    model = YOLOSegmentationWrapper(base_model)

    if TARGET_LAYER_INDEX >= len(base_model.model):
        raise IndexError("Indice de couche invalide.")

    target_layers = [
        base_model.model[TARGET_LAYER_INDEX]
    ]

    targets = [
        DefectTarget(CLASS_INDEX)
    ]

    images = load_images()

    print("\nInitialisation de Grad-CAM...")

    with GradCAM(
        model=model,
        target_layers=target_layers
    ) as cam:

        total = len(images)

        for index, image_path in enumerate(
            images,
            start=1
        ):

            generate_gradcam(
                cam=cam,
                image_path=image_path,
                device=device,
                targets=targets,
                index=index,
                total=total
            )

    generated = list(
        OUTPUT_DIR.glob("*_gradcam.jpg")
    )

    print("\n========== RÉSULTAT ==========")
    print(f"Images traitées : {len(images)}")
    print(f"Visualisations présentes : {len(generated)}")
    print(f"Dossier : {OUTPUT_DIR}")

    if generated:
        print("Grad-CAM : visualisations générées.")
    else:
        print("Aucune visualisation générée. Vérifier les erreurs ci-dessus.")


# ============================================================
# 9. POINT D'ENTRÉE
# ============================================================

if __name__ == "__main__":
    main()
