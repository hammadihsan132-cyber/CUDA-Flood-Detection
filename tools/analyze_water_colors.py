
from pathlib import Path
import cv2
import numpy as np
import csv

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "dataset" / "input_images"
MASK_DIR = ROOT / "dataset" / "ground_truth"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(exist_ok=True)


def calculate_current_threshold(image):
    """Reproduce the existing C++ HSV threshold."""

    bgr = image.astype(np.float32) / 255.0
    b, g, r = cv2.split(bgr)

    maximum = np.maximum(np.maximum(r, g), b)
    minimum = np.minimum(np.minimum(r, g), b)
    delta = maximum - minimum

    hue = np.zeros_like(maximum)

    nonzero = delta > 1e-6

    is_red = nonzero & (maximum == r)
    is_green = nonzero & ~is_red & (maximum == g)
    is_blue = nonzero & ~is_red & ~is_green

    hue[is_red] = 60.0 * np.mod(
        (g[is_red] - b[is_red]) / delta[is_red], 6.0
    )

    hue[is_green] = 60.0 * (
        (b[is_green] - r[is_green]) / delta[is_green] + 2.0
    )

    hue[is_blue] = 60.0 * (
        (r[is_blue] - g[is_blue]) / delta[is_blue] + 4.0
    )

    hue[hue < 0] += 360.0

    saturation = np.divide(
        delta,
        maximum,
        out=np.zeros_like(maximum),
        where=maximum > 1e-6
    )

    value = maximum * 255.0

    candidate = (
        (hue >= 170.0) &
        (hue <= 260.0) &
        (saturation >= 0.12) &
        (value >= 25.0)
    )

    return candidate, hue, saturation, value


def percentile(values, p):
    if values.size == 0:
        return 0.0
    return round(float(np.percentile(values, p)), 2)


rows = []

print("\n===== FLOODNET WATER COLOUR ANALYSIS =====")
print("=" * 85)

for image_path in sorted(IMAGE_DIR.glob("*.jpg")):

    mask_path = MASK_DIR / f"{image_path.stem}_lab.png"

    if not mask_path.exists():
        print("Missing mask:", mask_path.name)
        continue

    image = cv2.imread(str(image_path))
    labels = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or labels is None:
        print("Could not load:", image_path.name)
        continue

    if image.shape[:2] != labels.shape:
        print("Dimension mismatch:", image_path.name)
        continue

    candidate, hue, sat, val = calculate_current_threshold(image)

    water = labels == 5
    nonwater = ~water

    water_count = int(np.count_nonzero(water))
    nonwater_count = int(np.count_nonzero(nonwater))

    if water_count == 0:
        continue

    hits = int(np.count_nonzero(candidate & water))
    false_positives = int(np.count_nonzero(candidate & nonwater))
    predicted = int(np.count_nonzero(candidate))

    water_recall = 100 * hits / water_count

    water_precision = (
        100 * hits / predicted if predicted else 0
    )

    nonwater_fpr = (
        100 * false_positives / nonwater_count
        if nonwater_count else 0
    )

    row = {
        "Image": image_path.stem,
        "Water_Pixels": water_count,
        "Water_Percent": round(100 * water_count / labels.size, 3),
        "Current_Threshold_Water_Hits": hits,
        "Current_Threshold_Water_Recall_Percent": round(water_recall, 3),
        "Predicted_Pixels": predicted,
        "Candidate_Precision_Percent": round(water_precision, 3),
        "Nonwater_False_Positive_Rate": round(nonwater_fpr, 3),
    }

    for name, values in [
        ("Water_H", hue[water]),
        ("Water_S", sat[water]),
        ("Water_V", val[water]),
        ("Nonwater_H", hue[nonwater]),
        ("Nonwater_S", sat[nonwater]),
        ("Nonwater_V", val[nonwater]),
    ]:
        row[name + "_P10"] = percentile(values, 10)
        row[name + "_P50"] = percentile(values, 50)
        row[name + "_P90"] = percentile(values, 90)

    rows.append(row)

    print(
        f"{image_path.stem} | "
        f"Water: {row['Water_Percent']}% | "
        f"Threshold recall: {water_recall:.3f}% | "
        f"Candidate precision: {water_precision:.3f}%"
    )


if not rows:
    raise RuntimeError("No valid image-mask pairs were analyzed.")

csv_path = RESULT_DIR / "water_color_analysis.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nAnalysis completed.")
print("Images analyzed:", len(rows))
print("Saved:", csv_path)
