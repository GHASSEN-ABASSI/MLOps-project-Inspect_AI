"""Point d'entrée de production : ajoute CORS et /metrics à l'API existante.

Ne modifie pas main.py : on enveloppe l'application FastAPI de main.
Lancer avec : uvicorn backend.app.server:app
"""
import os
import time

from fastapi import HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)

from backend.app.main import app
from backend.app.monitoring import drift_status

REQUESTS = Counter(
    "inspectai_requests", "Requêtes HTTP", ["endpoint", "status"]
)
LATENCY = Histogram(
    "inspectai_request_latency_seconds",
    "Latence des requêtes",
    ["endpoint"],
    buckets=(0.01, 0.05, 0.1, 0.15, 0.25, 0.5, 1.0, 2.5),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def track_metrics(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    # Une seule étiquette pour les URL inconnues, sinon une série par URL
    path = request.url.path if "endpoint" in request.scope else "unmatched"
    if path != "/metrics":
        LATENCY.labels(path).observe(time.perf_counter() - start)
        REQUESTS.labels(path, str(response.status_code)).inc()
    return response


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/monitoring/status")
def monitoring_status() -> dict:
    try:
        return drift_status()
    except ValueError as error:
        raise HTTPException(status_code=503, detail=str(error))
