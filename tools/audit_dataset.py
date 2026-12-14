
from pathlib import Path
from collections import Counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "dataset" / "input_images"
MASK_DIR = ROOT / "dataset" / "ground_truth"

images = {
    p.stem: p for p in IMAGE_DIR.glob("*.jpg")
}

masks = {
    p.stem[:-4]: p for p in MASK_DIR.glob("*_lab.png")
}

image_ids = set(images)
mask_ids = set(masks)

paired_ids = sorted(image_ids & mask_ids)

missing_masks = sorted(image_ids - mask_ids)
missing_images = sorted(mask_ids - image_ids)

bad_files = []
class_pixels = Counter()

print("\n===== FLOODNET FULL DATASET AUDIT =====")
print("=" * 55)

print("Original images:", len(images))
print("Ground-truth masks:", len(masks))
print("Matched pairs:", len(paired_ids))
print("Missing masks:", missing_masks)
print("Missing images:", missing_images)

for i, image_id in enumerate(paired_ids, 1):

    image = cv2.imread(
        str(images[image_id]),
        cv2.IMREAD_COLOR
    )

    mask = cv2.imread(
        str(masks[image_id]),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None or mask is None:
        bad_files.append((image_id, "Unreadable file"))
        continue

    if image.shape[:2] != mask.shape:
        bad_files.append((
            image_id,
            "Dimension mismatch",
            image.shape[:2],
            mask.shape
        ))
        continue

    values, counts = np.unique(
        mask,
        return_counts=True
    )

    class_pixels.update({
        int(v): int(c)
        for v, c in zip(values, counts)
    })

    if i % 100 == 0:
        print(f"Checked {i}/{len(paired_ids)} pairs")

print("\n===== AUDIT RESULTS =====")
print("Total valid pairs:", len(paired_ids) - len(bad_files))
print("Invalid pairs:", len(bad_files))

print("\nInvalid files:")
for item in bad_files:
    print(item)

print("\n===== SEGMENTATION CLASS DISTRIBUTION =====")

for class_id, pixels in sorted(class_pixels.items()):
    print(f"Class {class_id}: {pixels:,} pixels")

print("\nDataset audit completed!")
