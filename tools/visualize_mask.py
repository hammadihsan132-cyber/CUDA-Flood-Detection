
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

image_path = ROOT / "dataset/input_images/6279.jpg"
mask_path = ROOT / "dataset/ground_truth/6279_lab.png"

output_dir = ROOT / "results"
output_dir.mkdir(exist_ok=True)

image = cv2.imread(str(image_path))
mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

if image is None or mask is None:
    raise FileNotFoundError("Image or ground-truth mask not found.")

# FloodNet class names
names = [
    "Background",
    "Building Flooded",
    "Building Non-Flooded",
    "Road Flooded",
    "Road Non-Flooded",
    "Water",
    "Tree",
    "Vehicle",
    "Pool",
    "Grass"
]

# BGR visualization palette
palette = np.array([
    [0, 0, 0],
    [0, 0, 255],
    [0, 165, 255],
    [0, 255, 255],
    [255, 0, 255],
    [255, 0, 0],
    [0, 255, 0],
    [255, 255, 0],
    [128, 0, 128],
    [0, 128, 128]
], dtype=np.uint8)

if mask.max() > 9:
    raise ValueError("Unexpected class ID in mask.")

# Resize using nearest-neighbor if required
if mask.shape != image.shape[:2]:
    mask = cv2.resize(
        mask,
        (image.shape[1], image.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

# Generate colorized mask
color_mask = palette[mask]

# Overlay ground truth on original image
overlay = cv2.addWeighted(
    image, 0.55,
    color_mask, 0.45,
    0
)

cv2.imwrite(
    str(output_dir / "6279_ground_truth_color.png"),
    color_mask
)

cv2.imwrite(
    str(output_dir / "6279_ground_truth_overlay.png"),
    overlay
)

print("Visualization completed!")
print("Original:", image.shape)
print("Mask:", mask.shape)

values, counts = np.unique(mask, return_counts=True)

for class_id, count in zip(values, counts):
    print(
        f"{names[class_id]}: "
        f"{count} pixels ({count / mask.size * 100:.2f}%)"
    )

print("Saved files in:", output_dir)
