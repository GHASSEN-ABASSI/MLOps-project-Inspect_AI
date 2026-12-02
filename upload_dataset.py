
from huggingface_hub import HfApi

api = HfApi()

repo_id = "Ghassen007/InspectAI-MVTec-YOLO"

api.upload_folder(
    folder_path="data/processed/yolo_mvtec",
    repo_id=repo_id,
    repo_type="dataset",
    commit_message="Upload InspectAI YOLO dataset"
)

print("Dataset InspectAI transféré avec succès !")
