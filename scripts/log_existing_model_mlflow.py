from pathlib import Path
import mlflow

# Utiliser la même base MLflow que l'interface web
mlflow.set_tracking_uri("sqlite:///mlflow_backup/mlflow.db")
mlflow.set_experiment("InspectAI-YOLO11n-Seg")

best_pt = Path("models/best.pt")
summary_dir = Path("mlflow_backup/summary")

if not best_pt.exists():
    raise FileNotFoundError(f"Modèle introuvable : {best_pt.resolve()}")

if not summary_dir.exists():
    raise FileNotFoundError(f"Rapports introuvables : {summary_dir.resolve()}")

params = {
    "model": "YOLO11n-Seg",
    "pretrained_weights": "yolo11n-seg.pt",
    "epochs_requested": 50,
    "imgsz": 640,
    "batch": 8,
    "device": "GPU 0",
    "workers": 2,
    "patience": 10,
    "optimizer": "AdamW",
    "learning_rate_reported": 0.002,
    "dataset": "MVTec AD converted to YOLO segmentation",
    "number_of_classes": 1,
    "class_0": "defect",
}

metrics = {
    "val_box_precision": 0.426,
    "val_box_recall": 0.316,
    "val_box_map50": 0.334,
    "val_box_map50_95": 0.179,
    "val_mask_precision": 0.612,
    "val_mask_recall": 0.276,
    "val_mask_map50": 0.334,
    "val_mask_map50_95": 0.161,
    "test_box_precision": 0.4148,
    "test_box_recall": 0.3597,
    "test_box_map50": 0.3513,
    "test_box_map50_95": 0.1699,
    "test_mask_precision": 0.4264,
    "test_mask_recall": 0.3316,
    "test_mask_map50": 0.3278,
    "test_mask_map50_95": 0.147,
}

with mlflow.start_run(run_name="yolo11n_seg_model_artifacts") as run:
    mlflow.log_params(params)
    mlflow.log_metrics(metrics)

    # Ajouter le vrai fichier du modèle
    mlflow.log_artifact(str(best_pt), artifact_path="weights")

    # Ajouter les rapports existants
    mlflow.log_artifacts(str(summary_dir), artifact_path="summary")

    mlflow.set_tags({
        "project": "InspectAI",
        "model_family": "YOLO11",
        "task": "segmentation",
        "training_status": "already_trained",
        "model_artifact": "best.pt",
    })

    print("\nEnregistrement terminé.")
    print("Run ID :", run.info.run_id)
    print("Modèle :", best_pt.resolve())
    print("Rapports :", summary_dir.resolve())

print("\nTracking URI :", mlflow.get_tracking_uri())
