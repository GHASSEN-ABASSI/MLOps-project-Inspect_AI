
from pathlib import Path

DATASET_ROOT = Path("data/raw/mvtec_anomaly_detection")

total_images = 0
total_masks = 0
total_missing_masks = 0
total_orphan_masks = 0

print("\n========== DATASET VERIFICATION ==========\n")

for category_dir in sorted(DATASET_ROOT.iterdir()):
    if not category_dir.is_dir():
        continue

    category = category_dir.name
    test_dir = category_dir / "test"
    gt_dir = category_dir / "ground_truth"

    if not test_dir.exists() or not gt_dir.exists():
        print(f"[SKIP] {category}: structure incomplete")
        continue

    category_images = 0
    category_masks = 0
    missing_masks = []
    orphan_masks = []

    for defect_dir in sorted(test_dir.iterdir()):
        if not defect_dir.is_dir() or defect_dir.name == "good":
            continue

        mask_dir = gt_dir / defect_dir.name

        for image_path in defect_dir.glob("*.png"):
            category_images += 1
            expected_mask = mask_dir / f"{image_path.stem}_mask.png"

            if expected_mask.exists():
                category_masks += 1
            else:
                missing_masks.append(str(image_path))

        if mask_dir.exists():
            image_stems = {p.stem for p in defect_dir.glob("*.png")}

            for mask_path in mask_dir.glob("*_mask.png"):
                image_stem = mask_path.name.removesuffix("_mask.png")

                if image_stem not in image_stems:
                    orphan_masks.append(str(mask_path))

    total_images += category_images
    total_masks += category_masks
    total_missing_masks += len(missing_masks)
    total_orphan_masks += len(orphan_masks)

    status = "OK" if not missing_masks and not orphan_masks else "CHECK"

    print(
        f"[{status}] {category}: "
        f"{category_images} defect images | "
        f"{category_masks} matching masks | "
        f"{len(missing_masks)} missing | "
        f"{len(orphan_masks)} orphan"
    )

print("\n=============== SUMMARY ===============")
print(f"Defect images       : {total_images}")
print(f"Matching masks      : {total_masks}")
print(f"Missing masks       : {total_missing_masks}")
print(f"Orphan masks        : {total_orphan_masks}")

if total_missing_masks == 0 and total_orphan_masks == 0:
    print("\nSUCCESS: All defect images have matching masks.")
else:
    print("\nWARNING: Some image-mask correspondences need inspection.")
