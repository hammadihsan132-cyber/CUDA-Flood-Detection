
from pathlib import Path
import cv2
import numpy as np
import csv

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

SPLITS = ["train", "validation", "test"]
NUM_CLASSES = 10

all_results = []

print("\n===== FLOODNET CLASS DISTRIBUTION =====")

for split in SPLITS:

    mask_dir = DATASET / split / "ground_truth"

    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    total_pixels = 0
    invalid_masks = []

    masks = sorted(mask_dir.glob("*_lab.png"))

    print("\n" + "=" * 55)
    print("SPLIT:", split)
    print("Total masks:", len(masks))

    for i, path in enumerate(masks):

        mask = cv2.imread(
            str(path),
            cv2.IMREAD_UNCHANGED
        )

        if mask is None or mask.ndim != 2:
            invalid_masks.append(path.name)
            continue

        values, frequencies = np.unique(
            mask,
            return_counts=True
        )

        for value, frequency in zip(values, frequencies):

            if 0 <= value < NUM_CLASSES:
                counts[int(value)] += int(frequency)
            else:
                invalid_masks.append(
                    f"{path.name}: unexpected class {value}"
                )

        total_pixels += mask.size

        if (i + 1) % 100 == 0:
            print(f"Processed {i+1}/{len(masks)} masks")

    print("\nCLASS DISTRIBUTION")

    for class_id in range(NUM_CLASSES):

        pixels = int(counts[class_id])

        percentage = (
            pixels / total_pixels * 100
            if total_pixels else 0
        )

        print(
            f"Class {class_id}: "
            f"{pixels:,} pixels "
            f"({percentage:.4f}%)"
        )

        all_results.append({
            "Split": split,
            "Class_ID": class_id,
            "Pixels": pixels,
            "Percentage": round(percentage, 5)
        })

    print("Total pixels:", f"{total_pixels:,}")
    print("Invalid masks:", len(invalid_masks))

    if invalid_masks:
        print("Examples:", invalid_masks[:10])

csv_path = RESULTS / "class_distribution.csv"

with open(csv_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "Split",
            "Class_ID",
            "Pixels",
            "Percentage"
        ]
    )

    writer.writeheader()
    writer.writerows(all_results)

print("\n===== ANALYSIS COMPLETED =====")
print("Saved report:", csv_path)
