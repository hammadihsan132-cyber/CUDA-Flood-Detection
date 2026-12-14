
from pathlib import Path
import cv2
import numpy as np
import joblib
import csv

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "dataset" / "input_images"
MASK_DIR = ROOT / "dataset" / "ground_truth"
MODEL_PATH = ROOT / "models" / "water_logistic_model.joblib"

OUTPUT_DIR = ROOT / "results" / "classifier_diagnostics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VALIDATION_IDS = ["6279", "6287", "6332", "6354"]

CHUNK_SIZE = 250000
THRESHOLD = 0.50


def extract_features(pixels):

    p = pixels.astype(np.float32) / 255.0

    b, g, r = p[:, 0], p[:, 1], p[:, 2]

    maximum = np.maximum(np.maximum(r, g), b)
    minimum = np.minimum(np.minimum(r, g), b)
    delta = maximum - minimum

    hue = np.zeros_like(maximum)

    valid = delta > 1e-6

    red = valid & (maximum == r)
    green = valid & ~red & (maximum == g)
    blue = valid & ~red & ~green

    hue[red] = 60 * np.mod(
        (g[red] - b[red]) / delta[red], 6
    )

    hue[green] = 60 * (
        (b[green] - r[green]) / delta[green] + 2
    )

    hue[blue] = 60 * (
        (r[blue] - g[blue]) / delta[blue] + 4
    )

    hue[hue < 0] += 360

    saturation = np.divide(
        delta,
        maximum,
        out=np.zeros_like(delta),
        where=maximum > 1e-6
    )

    total = r + g + b

    rr = np.divide(
        r, total, out=np.zeros_like(r), where=total > 1e-6
    )

    gr = np.divide(
        g, total, out=np.zeros_like(g), where=total > 1e-6
    )

    br = np.divide(
        b, total, out=np.zeros_like(b), where=total > 1e-6
    )

    angle = np.deg2rad(hue)

    return np.column_stack([
        b, g, r,
        np.sin(angle),
        np.cos(angle),
        saturation,
        maximum,
        rr, gr, br
    ]).astype(np.float32)


def make_panel(image, label):

    resized = cv2.resize(
        image, (900, 675),
        interpolation=cv2.INTER_AREA
    )

    panel = cv2.copyMakeBorder(
        resized, 45, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(35, 35, 35)
    )

    cv2.putText(
        panel, label, (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (255, 255, 255), 2
    )

    return panel


print("\n===== CLASSIFIER VISUALIZATION =====")

model = joblib.load(MODEL_PATH)

results = []

for image_id in VALIDATION_IDS:

    image = cv2.imread(
        str(IMAGE_DIR / f"{image_id}.jpg")
    )

    labels = cv2.imread(
        str(MASK_DIR / f"{image_id}_lab.png"),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None or labels is None:
        raise FileNotFoundError(image_id)

    if image.shape[:2] != labels.shape:
        raise ValueError(f"Dimension mismatch: {image_id}")

    height, width = labels.shape

    flat_image = image.reshape(-1, 3)

    prediction = np.zeros(
        len(flat_image), dtype=bool
    )

    for start in range(0, len(flat_image), CHUNK_SIZE):

        end = min(start + CHUNK_SIZE, len(flat_image))

        features = extract_features(
            flat_image[start:end]
        )

        probabilities = model.predict_proba(
            features
        )[:, 1]

        prediction[start:end] = probabilities >= THRESHOLD

    prediction = prediction.reshape(height, width)

    ground_truth = labels == 5

    TP = int(np.count_nonzero(prediction & ground_truth))
    FP = int(np.count_nonzero(prediction & ~ground_truth))
    FN = int(np.count_nonzero(~prediction & ground_truth))
    TN = int(np.count_nonzero(~prediction & ~ground_truth))

    iou = TP / (TP + FP + FN) if TP + FP + FN else 0
    dice = 2 * TP / (2 * TP + FP + FN) if 2 * TP + FP + FN else 0

    precision = TP / (TP + FP) if TP + FP else 0
    recall = TP / (TP + FN) if TP + FN else 0

    gt_percent = ground_truth.mean() * 100
    pred_percent = prediction.mean() * 100

    # Red = predicted water
    predicted_overlay = image.copy()
    predicted_overlay[prediction] = (
        0.55 * image[prediction] +
        0.45 * np.array([0, 0, 255])
    ).astype(np.uint8)

    # Green = actual water
    ground_truth_overlay = image.copy()
    ground_truth_overlay[ground_truth] = (
        0.55 * image[ground_truth] +
        0.45 * np.array([0, 255, 0])
    ).astype(np.uint8)

    # Save binary prediction
    mask_output = (
        prediction.astype(np.uint8) * 255
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{image_id}_predicted_mask.png"),
        mask_output
    )

    # Save three-panel comparison
    panels = [
        make_panel(image, "ORIGINAL IMAGE"),
        make_panel(predicted_overlay, "PREDICTED WATER - RED"),
        make_panel(ground_truth_overlay, "GROUND TRUTH - GREEN")
    ]

    comparison = np.hstack(panels)

    output_path = OUTPUT_DIR / f"{image_id}_comparison.jpg"

    cv2.imwrite(str(output_path), comparison)

    result = {
        "Image": image_id,
        "IoU": round(iou, 5),
        "Dice": round(dice, 5),
        "Precision": round(precision, 5),
        "Recall": round(recall, 5),
        "Ground_Truth_Water_Percent": round(gt_percent, 3),
        "Predicted_Water_Percent": round(pred_percent, 3),
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN
    }

    results.append(result)

    print(f"\nImage: {image_id}")
    print(f"Ground truth water: {gt_percent:.3f}%")
    print(f"Predicted water: {pred_percent:.3f}%")
    print(f"IoU: {iou:.5f}")
    print(f"Dice: {dice:.5f}")
    print(f"Precision: {precision:.5f}")
    print(f"Recall: {recall:.5f}")
    print(f"TP: {TP} | FP: {FP} | FN: {FN} | TN: {TN}")

with open(
    OUTPUT_DIR / "diagnostic_metrics.csv",
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print("\nVisualization completed!")
print("Output folder:", OUTPUT_DIR)
