# Guide de lancement InspectAI

Commandes PowerShell, à lancer depuis la racine du projet. Elles correspondent à la branche `Abir` avec les corrections de l'audit.

## 1. Prérequis

- Python 3.11 (version de la CI et de Docker) ou plus récent. Testé aussi avec 3.14.
- Node.js 22 ou plus récent.
- Docker Desktop, seulement pour Docker et le Blue/Green Docker.

```powershell
python -m pip install -r requirements.txt
```
```powershell
npm --prefix frontend install
```

## 2. Modèle

L'API utilise `models/best.pt`, ou `models/best.onnx` si le premier est absent. Pour vérifier `best.pt` :

```powershell
(Get-FileHash models/best.pt -Algorithm MD5).Hash
```

Résultat attendu : `7B547F5B825755B38C19F46727A0EA1B`.

## 3. Backend

```powershell
python -m uvicorn backend.app.server:app --port 8000
```

| Adresse | Contenu |
|---|---|
| http://localhost:8000/health | État du service |
| http://localhost:8000/docs | Documentation interactive |
| http://localhost:8000/metrics | Métriques Prometheus |
| http://localhost:8000/monitoring/status | Dérive, ou 503 si les données manquent |

Utilisez bien `server:app`. Avec `main:app`, il n'y a ni CORS, ni `/metrics`, ni `/monitoring/status`.

## 4. Frontend

Dans un second terminal :

```powershell
npm --prefix frontend run dev
```

Ouvrez http://127.0.0.1:5173.

## 5. Monitoring

### Essai complet

Avec le backend lancé sur le port 8000 et **sans** `DRIFT_MIN_OBSERVATIONS`, dans un autre terminal :

```powershell
python -m scripts.fill_monitoring
```

Le script envoie 200 images normales, puis 200 dégradées. Comptez environ 3 minutes. Cliquez ensuite sur **Refresh** ou **Retry** dans l'onglet Monitoring : la dérive doit apparaître.

Pour le cas stable, sans dérive attendue :

```powershell
python -m scripts.fill_monitoring --normal
```

Les anciens journaux sont renommés, pas supprimés.

### Rapport Evidently

```powershell
python -m pip install -r requirements-monitoring.txt
```

Ce fichier impose `pandas` inférieur à 3 : pip peut donc rétrograder votre version. Un environnement virtuel évite de toucher à vos autres projets.

```powershell
python -m src.monitoring.report --reference data/production/reference.csv --current data/production/predictions.csv
```

Le rapport HTML est créé dans `reports/drift/`.

### Démonstration pour la soutenance (données simulées)

```powershell
python -m scripts.demo_drift
```

Préparez un rapport de secours avant l'oral avec `python -m scripts.demo_drift --fast`, puis ouvrez-le au besoin avec `--backup`.

## 6. Docker Compose

Arrêtez d'abord le backend et le frontend locaux, qui utilisent les mêmes ports.

```powershell
docker compose up --build
```

Interface : http://localhost:5173. API : http://localhost:8000. La première construction prend plusieurs minutes et l'image backend pèse environ 2,7 Go.

```powershell
docker compose down
```

Prometheus et Grafana ne font pas partie du projet : aucune commande ne les lance.

## 7. Blue/Green

### Sans Docker

```powershell
python scripts/bluegreen_local.py start
```
```powershell
python scripts/bluegreen_local.py switch
```
```powershell
python scripts/bluegreen_local.py stop
```

Le proxy répond sur http://localhost:8088. `best.pt` est obligatoire.

### Avec Docker

```powershell
./scripts/deploy_bluegreen.ps1
```

Le proxy répond sur http://localhost:8080. Ce port doit être libre : il était occupé par un autre programme sur le poste audité. Le script modifie `deploy/ACTIVE` et `deploy/nginx/active.conf`, suivis par Git.

## 8. Tests

| Vérification | Commande |
|---|---|
| Tests backend | `python -m pytest` |
| Tests Evidently | `python -m pytest tests/monitoring` |
| Style des tests | `python -m flake8 backend/tests --max-line-length 88` |
| Style du frontend | `npm --prefix frontend run lint` |
| Build du frontend | `npm --prefix frontend run build` |
| Fichier Compose | `docker compose config -q` |

Dépendances de test : `python -m pip install pytest pytest-cov httpx flake8`.

## 9. Scripts qui demandent le dataset ou MLflow

| Script | Prérequis |
|---|---|
| `scripts/compare_pt_onnx.py`, `test_onnx.py` | `data/processed/yolo_mvtec` |
| `scripts/gradcam_yolo.py` | Dataset et `python -m pip install grad-cam` |
| `dvc repro` | Dataset |
| `scripts/verify_registry.py` | Base `mlflow_backup/mlflow.db` de Ghassen |

`compare_pt_onnx.py` et `gradcam_yolo.py` écrivent dans `reports/` et remplacent les résultats existants.

## 10. Dépannage

| Symptôme | Cause et solution |
|---|---|
| `Modèle introuvable` | Aucun modèle dans `models/` |
| `HTTP 503` dans Monitoring | Moins de 200 lignes de référence ou de prédictions : lancer `fill_monitoring` |
| Erreur 502 juste après le démarrage de Docker | Le modèle charge encore : attendre que le backend soit `healthy` |
| `node.exe: not found` pendant le build Docker | `frontend/.dockerignore` manquant |
| `Unable to locate credentials` avec DVC | Clés S3 du bucket non configurées |
| Port déjà utilisé | `Get-NetTCPConnection -LocalPort 8000` pour trouver le programme |
