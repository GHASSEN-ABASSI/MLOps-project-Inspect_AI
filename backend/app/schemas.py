from typing import List, Optional
from pydantic import BaseModel


class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    box: List[float]
    polygon: List[List[float]]


class PredictionResponse(BaseModel):
    image_width: int
    image_height: int
    number_of_detections: int
    detections: List[Detection]
    latency: Optional[float] = None