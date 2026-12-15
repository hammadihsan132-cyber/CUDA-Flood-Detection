
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "results" / "water_image_candidates.csv"
IMAGE_DIR = ROOT / "dataset" / "validation" / "input_images"

with open(CSV_PATH, newline="") as f:
    records = list(csv.DictReader(f))


def get_image_path(image_id):
    for ext in [".jpg", ".jpeg", ".png"]:
        path = IMAGE_DIR / (image_id + ext)
        if path.exists():
            return path
    return None


groups = {
    "NEGATIVE CONTROL (0% water)": [],
    "LOW WATER (0-5%)": [],
    "MEDIUM WATER (5-20%)": [],
    "HIGH WATER (20-50%)": [],
    "VERY HIGH WATER (>50%)": []
}

for row in records:
    water = float(row["water_percent"])
    image_path = get_image_path(row["image"])

    if image_path is None:
        continue

    row["image_path"] = str(image_path)

    if water == 0:
        groups["NEGATIVE CONTROL (0% water)"].append(row)
    elif water <= 5:
        groups["LOW WATER (0-5%)"].append(row)
    elif water <= 20:
        groups["MEDIUM WATER (5-20%)"].append(row)
    elif water <= 50:
        groups["HIGH WATER (20-50%)"].append(row)
    else:
        groups["VERY HIGH WATER (>50%)"].append(row)


targets = {
    "NEGATIVE CONTROL (0% water)": 0,
    "LOW WATER (0-5%)": 2.5,
    "MEDIUM WATER (5-20%)": 12.5,
    "HIGH WATER (20-50%)": 35,
    "VERY HIGH WATER (>50%)": 75
}

selected = []

print("\n===== STRATIFIED WATER TEST SAMPLES =====")

for category, rows in groups.items():

    target = targets[category]

    rows.sort(
        key=lambda r: abs(float(r["water_percent"]) - target)
    )

    print(f"\n{category}")
    print("Available images:", len(rows))

    for row in rows[:5]:
        print(
            f"Image: {row['image']} | "
            f"Water: {row['water_percent']}% | "
            f"Path: {row['image_path']}"
        )
        selected.append(row)

output = ROOT / "results" / "selected_water_test_samples.csv"

if selected:
    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=selected[0].keys()
        )
        writer.writeheader()
        writer.writerows(selected)

print("\nSelected images:", len(selected))
print("Saved:", output)
print("\nSAMPLE SELECTION COMPLETED")
