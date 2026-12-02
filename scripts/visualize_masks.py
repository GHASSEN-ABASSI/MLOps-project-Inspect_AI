
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

root = Path("data/raw/mvtec_anomaly_detection")

category = "bottle"
defect_type = "broken_large"
image_name = "000.png"

image_path = root / category / "test" / defect_type / image_name
mask_path = root / category / "ground_truth" / defect_type / "000_mask.png"

image = cv2.imread(str(image_path))
mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

if image is None or mask is None:
    raise FileNotFoundError("Image or mask not found.")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

print("Image dimensions:", image.shape)
print("Mask dimensions:", mask.shape)
print("Mask unique values:", set(mask.flatten().tolist()))

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(image)
axes[0].set_title("Original image")

axes[1].imshow(mask, cmap="gray")
axes[1].set_title("Ground truth mask")

axes[2].imshow(image)
axes[2].imshow(mask, cmap="Reds", alpha=0.5)
axes[2].set_title("Defect overlay")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()
