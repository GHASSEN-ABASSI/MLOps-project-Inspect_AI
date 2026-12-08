from pathlib import Path
from mlflow import MlflowClient

uri = "sqlite:///mlflow_backup/mlflow.db"
client = MlflowClient(tracking_uri=uri)

model = client.get_registered_model("InspectAI-YOLO11n-Seg")
version = client.get_model_version("InspectAI-YOLO11n-Seg", "1")

print("Nom :", model.name)
print("Version :", version.version)
print("Statut :", version.status)
print("Source :", version.source)
print("Source accessible localement :", Path(version.source).exists())
print("Best.pt local :", Path("models/best.pt").exists())
print("Taille best.pt :", Path("models/best.pt").stat().st_size if Path("models/best.pt").exists() else "Introuvable")
