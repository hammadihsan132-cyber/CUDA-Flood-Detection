
from pathlib import Path
import cv2
import numpy as np
import csv

ROOT = Path(__file__).resolve().parents[1]

MASK_DIR = ROOT / "dataset" / "validation" / "ground_truth"
IMAGE_DIR = ROOT / "dataset" / "validation" / "input_images"

CLASS_NAMES = {
    0: "Background",
    1: "Building Flooded",
    2: "Building Non-Flooded",
    3: "Road Flooded",
    4: "Road Non-Flooded",
    5: "Water",
    6: "Tree",
    7: "Vehicle",
    8: "Pool",
    9: "Grass"
}

records = []

mask_files = sorted(MASK_DIR.glob("*_lab.png"))

print("\n===== VALIDATION WATER IMAGE SEARCH =====")
print("Validation masks found:", len(mask_files))

for index, mask_path in enumerate(mask_files, 1):

    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_UNCHANGED
    )

    if mask is None or mask.ndim != 2:
        print("Skipping invalid mask:", mask_path.name)
        continue

    counts = np.bincount(
        mask.astype(np.int64).ravel(),
        minlength=10
    )

    image_id = mask_path.stem.replace("_lab", "")

    image_path = None

    for ext in [".jpg", ".jpeg", ".png"]:
        candidate = IMAGE_DIR / (image_id + ext)

        if candidate.exists():
            image_path = candidate
            break

    total_pixels = mask.size

    records.append({
        "image": image_id,
        "water_pixels": int(counts[5]),
        "water_percent": round(
            counts[5] * 100 / total_pixels, 4
        ),
        "flooded_building_pixels": int(counts[1]),
        "flooded_road_pixels": int(counts[3]),
        "pool_pixels": int(counts[8]),
        "original_image_found": image_path is not None
    })

    if index % 100 == 0:
        print(f"Processed {index}/{len(mask_files)} masks")

records.sort(
    key=lambda x: x["water_pixels"],
    reverse=True
)

output = ROOT / "results" / "water_image_candidates.csv"
output.parent.mkdir(parents=True, exist_ok=True)

if records:
    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=records[0].keys()
        )
        writer.writeheader()
        writer.writerows(records)

water_images = [
    r for r in records
    if r["water_pixels"] > 0
    and r["original_image_found"]
]

print("\n===== SEARCH SUMMARY =====")
print("Total masks processed:", len(records))
print("Images containing Water:", len(water_images))

print("\n===== TOP 10 WATER IMAGES =====")

for row in water_images[:10]:
    print(
        f"{row['image']}: "
        f"{row['water_pixels']:,} water pixels "
        f"({row['water_percent']}%)"
    )

print("\nCSV saved:", output)
print("\nSEARCH COMPLETED")
