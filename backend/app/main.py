
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, Response

from backend.app.inference import inspector
from backend.app.schemas import PredictionResponse


app = FastAPI(
    title="InspectAI API",
    description="API de détection et segmentation des défauts industriels",
    version="1.0.0"
)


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

    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Le fichier image est vide."
            )

        result = inspector.predict(image_bytes, confidence)

        return JSONResponse(content=result)

    except HTTPException:
        raise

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

    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Le fichier image est vide."
            )

        annotated_image = inspector.predict_annotated(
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

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant la visualisation : {str(error)}"
        )
