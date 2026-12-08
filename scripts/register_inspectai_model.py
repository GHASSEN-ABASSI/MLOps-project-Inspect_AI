import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

TRACKING_URI = "sqlite:///mlflow_backup/mlflow.db"
RUN_ID = "d3f3ea6ad8fd489f9613bce9268de975"
MODEL_NAME = "InspectAI-YOLO11n-Seg"

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient(tracking_uri=TRACKING_URI)

run = client.get_run(RUN_ID)
source = run.info.artifact_uri.rstrip("/") + "/weights"

try:
    client.get_registered_model(MODEL_NAME)
    print("Le modèle existe déjà.")
except MlflowException:
    client.create_registered_model(
        MODEL_NAME,
        description="Modèle YOLO11n-Seg entraîné sur MVTec AD pour InspectAI."
    )
    print("Modèle créé.")

version = client.create_model_version(
    name=MODEL_NAME,
    source=source,
    run_id=RUN_ID,
    description="Première version : poids best.pt du modèle YOLO11n-Seg."
)

print("Version créée :", version.version)
print("Statut :", version.status)
print("Source :", source)
