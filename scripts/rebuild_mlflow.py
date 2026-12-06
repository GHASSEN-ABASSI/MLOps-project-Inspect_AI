from pathlib import Path
import csv
import mlflow

ROOT = Path(__file__).resolve().parent.parent
BACKUP = ROOT / "mlflow_backup"
TRACKING = ROOT / "mlflow_local"
SUMMARY = BACKUP / "summary"
MODEL = BACKUP / "best.pt"

TRACKING.mkdir(exist_ok=True)

mlflow.set_tracking_uri(f"sqlite:///{(TRACKING / 'mlflow.db').as_posix()}")
mlflow.set_experiment("InspectAI-YOLO11n-Seg")

params = {
    "model": "YOLO11n-Seg",
    "epochs": 50,
    "imgsz": 640,
    "batch": 8,
    "device": "GPU 0 - Tesla T4",
    "workers": 2,
    "patience": 10,
    "optimizer": "AdamW",
    "learning_rate": 0.002,
    "dataset": "MVTec AD",
    "number_of_classes": 1,
}

metrics = {}
with open(SUMMARY / "metrics_summary.csv", newline="", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        metrics[row["metric"]] = float(row["value"])

with mlflow.start_run(run_name="Kaggle_50_epochs_reconstructed"):
    mlflow.log_params(params)
    mlflow.log_metrics(metrics)
    mlflow.set_tags({
        "project": "InspectAI",
        "source": "Kaggle",
        "tracking_status": "reconstructed_from_export",
        "training_reexecuted": "false"
    })
    mlflow.log_artifact(str(MODEL), artifact_path="model_weights")

    for filename in ["metrics_summary.csv", "training_parameters.yaml", "experiment_summary.json"]:
        mlflow.log_artifact(str(SUMMARY / filename), artifact_path="reports")

    print("Run ID :", mlflow.active_run().info.run_id)

print("SUCCESS : MLflow reconstruit avec", len(metrics), "metriques.")
