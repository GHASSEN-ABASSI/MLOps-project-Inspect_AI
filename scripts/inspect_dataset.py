
from pathlib import Path

# Chemin du dataset MVTec AD
DATASET_DIR = Path("data/raw/mvtec_anomaly_detection")


def inspect_dataset():
    print("=" * 55)
    print("       INSPECTAI - DATASET INSPECTION")
    print("=" * 55)

    if not DATASET_DIR.exists():
        print("Dataset introuvable :", DATASET_DIR.resolve())
        return

    categories = [
        path for path in DATASET_DIR.iterdir()
        if path.is_dir()
    ]

    if not categories:
        print("Aucune catégorie détectée.")
        print("Le dataset est-il correctement extrait ?")
        return

    print(f"\nNombre de catégories : {len(categories)}")

    for category in sorted(categories):
        category_path = category
        train_good = category_path / "train" / "good"
        test_path = category_path / "test"
        ground_truth = category_path / "ground_truth"

        normal_count = (
            len(list(train_good.glob("*.png")))
            if train_good.exists() else 0
        )

        defect_count = 0
        if test_path.exists():
            defect_count = sum(
                len(list(folder.glob("*.png")))
                for folder in test_path.iterdir()
                if folder.is_dir() and folder.name != "good"
            )

        mask_count = 0
        if ground_truth.exists():
            mask_count = sum(
                len(list(folder.glob("*.png")))
                for folder in ground_truth.iterdir()
                if folder.is_dir()
            )

        print(f"\nCatégorie : {category.name}")
        print(f"  Images normales : {normal_count}")
        print(f"  Images défectueuses : {defect_count}")
        print(f"  Masques disponibles : {mask_count}")


if __name__ == "__main__":
    inspect_dataset()
