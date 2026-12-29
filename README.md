# InspectAI

Détection et segmentation de défauts industriels (MVTec AD) avec YOLO11n-Seg :
API FastAPI, interface React, journal des prédictions et suivi de la dérive.

## Architecture

    React (5173) -> FastAPI (8000) -> YOLO11n-Seg
                        |-> data/production/predictions.csv
                        |-> /monitoring/status (KS, chi², PSI) -> onglet Monitoring
                        |-> /metrics (Prometheus)

## Prérequis

Python 3.11, Node.js 22, Docker Desktop (facultatif).

Le modèle `models/best.pt` est suivi par DVC. S'il est absent, l'API utilise
`models/best.onnx`, présent dans le dépôt.

## Lancement

Avec Docker, à la racine :

    docker compose up --build

Sans Docker, terminal 1 (racine) :

    pip install -r requirements.txt
    uvicorn backend.app.server:app --port 8000

Terminal 2 (`frontend`) :

    npm install
    npm run dev

Interface : http://localhost:5173. Documentation de l'API : http://localhost:8000/docs.

## API

| Route | Rôle |
|---|---|
| `GET /health` | État du service |
| `POST /predict` | Détections (boîtes, polygones, confiance) |
| `POST /predict/visual` | Image annotée |
| `GET /monitoring/status` | Dérive (503 si données insuffisantes) |
| `GET /metrics` | Métriques Prometheus |

## Monitoring

La dérive compare `reference.csv` aux 500 dernières prédictions. Il faut 200
lignes de chaque par défaut (`DRIFT_MIN_OBSERVATIONS`). Une variable dérive si
PSI >= 0,2. Le réentraînement est recommandé si au moins 30 % des variables
dérivent ou si le PSI maximal atteint 0,2. Les p-values KS et chi² sont
indicatives.

Essai (quelques minutes) : lancer l'API, puis dans un autre terminal
`python -m scripts.fill_monitoring`. Ne pas abaisser `DRIFT_MIN_OBSERVATIONS` :
avec 40 images, le PSI signale une dérive même sans changement.

## Rapport Evidently et démonstration

    pip install -r requirements-monitoring.txt
    python -m scripts.make_sample_data
    python -m src.monitoring.report
    python -m scripts.demo_drift

La démonstration utilise des données simulées.

## Tests

    pip install pytest httpx scipy
    pytest

## Résultats (jeu de test)

| Mesure | Boîtes | Masques |
|---|---|---|
| Précision | 0,415 | 0,426 |
| Rappel | 0,360 | 0,332 |
| mAP50 | 0,351 | 0,328 |
| mAP50-95 | 0,170 | 0,147 |

## Limites

Le rappel est trop faible pour un usage industriel. Le réentraînement
automatique, les alertes Prometheus et Grafana ne sont pas implémentés.
