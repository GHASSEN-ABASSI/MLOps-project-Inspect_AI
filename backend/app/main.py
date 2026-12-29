
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, Response
from PIL import UnidentifiedImageError

from backend.app.inference import inspector
from backend.app.monitoring import log_prediction
from backend.app.schemas import PredictionResponse

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB

# Un seul fil pour le modèle : une prédiction à la fois, sans bloquer l'API
MODEL_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yolo")


app = FastAPI(
    title="InspectAI API",
    description="API de détection et segmentation des défauts industriels",
    version="1.0.0"
)


async def _validate_and_read_image(file: UploadFile, confidence: float) -> bytes:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Veuillez envoyer un fichier image."
        )

    if not 0 <= confidence <= 1:
        raise HTTPException(
            status_code=400,
            detail="La confiance doit être comprise entre 0 et 1."
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Le fichier image est vide."
        )

    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Le fichier image dépasse la taille maximale autorisée (10 Mo)."
        )

    return image_bytes


def _predict_and_log(image_bytes: bytes, confidence: float) -> dict:
    result = inspector.predict(image_bytes, confidence)
    try:
        log_prediction(image_bytes, result)
    except Exception:  # le journal ne doit jamais bloquer une prédiction
        logging.exception("Journalisation impossible")
    return result


@app.get("/")
def home():
    return {
        "message": "InspectAI API is running",
        "model": "YOLO11n-Seg"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(...),
    confidence: float = 0.25
):
    image_bytes = await _validate_and_read_image(file, confidence)

    try:
        result = await asyncio.get_running_loop().run_in_executor(
            MODEL_EXECUTOR, _predict_and_log, image_bytes, confidence
        )
        return JSONResponse(content=result)

    except HTTPException:
        raise

    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail="Le fichier image est invalide ou corrompu."
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant la prédiction : {str(error)}"
        )


@app.post("/predict/visual")
async def predict_visual(
    file: UploadFile = File(...),
    confidence: float = 0.25
):
    image_bytes = await _validate_and_read_image(file, confidence)

    try:
        annotated_image = await asyncio.get_running_loop().run_in_executor(
            MODEL_EXECUTOR,
            inspector.predict_annotated,
            image_bytes,
            confidence
        )

        return Response(
            content=annotated_image,
            media_type="image/png",
            headers={
                "Content-Disposition": "inline; filename=inspectai_result.png"
            }
        )

    except HTTPException:
        raise

    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail="Le fichier image est invalide ou corrompu."
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant la visualisation : {str(error)}"
        )
