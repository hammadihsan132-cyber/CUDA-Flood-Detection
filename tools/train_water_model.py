
from pathlib import Path
import cv2
import numpy as np
import json
import csv
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# -------------------------------------------------
# PROJECT CONFIGURATION
# -------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "dataset" / "input_images"
MASK_DIR = ROOT / "dataset" / "ground_truth"
RESULT_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"

RESULT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

WATER_CLASS = 5
SAMPLES_PER_CLASS = 3000
CHUNK_SIZE = 250000
RANDOM_SEED = 42
PREDICTION_THRESHOLD = 0.50

VALIDATION_IDS = {"6279", "6287", "6332", "6354"}

FEATURE_NAMES = [
    "B", "G", "R",
    "Hue_Sin", "Hue_Cos",
    "Saturation", "Value",
    "Red_Ratio", "Green_Ratio", "Blue_Ratio"
]

rng = np.random.default_rng(RANDOM_SEED)


# -------------------------------------------------
# FEATURE EXTRACTION
# -------------------------------------------------

def extract_features(pixels):

    p = pixels.astype(np.float32) / 255.0

    b = p[:, 0]
    g = p[:, 1]
    r = p[:, 2]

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

    value = maximum

    angle = np.deg2rad(hue)

    total = r + g + b

    red_ratio = np.divide(
        r, total,
        out=np.zeros_like(r),
        where=total > 1e-6
    )

    green_ratio = np.divide(
        g, total,
        out=np.zeros_like(g),
        where=total > 1e-6
    )

    blue_ratio = np.divide(
        b, total,
        out=np.zeros_like(b),
        where=total > 1e-6
    )

    return np.column_stack([
        b, g, r,
        np.sin(angle),
        np.cos(angle),
        saturation,
        value,
        red_ratio,
        green_ratio,
        blue_ratio
    ]).astype(np.float32)


# -------------------------------------------------
# LOAD AND SAMPLE TRAINING DATA
# -------------------------------------------------

image_paths = sorted(IMAGE_DIR.glob("*.jpg"))

available_ids = {p.stem for p in image_paths}

missing = VALIDATION_IDS - available_ids

if missing:
    raise FileNotFoundError(
        f"Validation images missing: {sorted(missing)}"
    )

train_ids = sorted(available_ids - VALIDATION_IDS)

X_parts = []
y_parts = []

print("\n===== WATER CLASSIFIER TRAINING =====")
print("Training images:", len(train_ids))
print("Validation images:", sorted(VALIDATION_IDS))

for image_id in train_ids:

    image = cv2.imread(
        str(IMAGE_DIR / f"{image_id}.jpg")
    )

    mask = cv2.imread(
        str(MASK_DIR / f"{image_id}_lab.png"),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None or mask is None:
        raise FileNotFoundError(
            f"Could not load image/mask: {image_id}"
        )

    if image.shape[:2] != mask.shape:
        raise ValueError(
            f"Dimension mismatch: {image_id}"
        )

    labels = mask.reshape(-1) == WATER_CLASS

    positive_indices = np.flatnonzero(labels)
    negative_indices = np.flatnonzero(~labels)

    n = min(
        SAMPLES_PER_CLASS,
        len(positive_indices),
        len(negative_indices)
    )

    if n == 0:
        raise ValueError(
            f"Insufficient samples: {image_id}"
        )

    pos = rng.choice(
        positive_indices,
        n,
        replace=False
    )

    neg = rng.choice(
        negative_indices,
        n,
        replace=False
    )

    selected = np.concatenate([pos, neg])

    pixels = image.reshape(-1, 3)[selected]

    features = extract_features(pixels)

    labels_sampled = np.concatenate([
        np.ones(n, dtype=np.uint8),
        np.zeros(n, dtype=np.uint8)
    ])

    X_parts.append(features)
    y_parts.append(labels_sampled)

    print(
        f"{image_id}: "
        f"{n} water + {n} non-water samples"
    )


X_train = np.vstack(X_parts)
y_train = np.concatenate(y_parts)

print("\nTotal training samples:", len(y_train))
print("Water samples:", np.sum(y_train == 1))
print("Non-water samples:", np.sum(y_train == 0))


# -------------------------------------------------
# TRAIN LOGISTIC REGRESSION
# -------------------------------------------------

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver="lbfgs",
        random_state=RANDOM_SEED
    ))
])

print("\nTraining model...")

model.fit(X_train, y_train)

print("Training completed!")


# -------------------------------------------------
# VALIDATION
# -------------------------------------------------

def evaluate_image(image_id):

    image = cv2.imread(
        str(IMAGE_DIR / f"{image_id}.jpg")
    )

    mask = cv2.imread(
        str(MASK_DIR / f"{image_id}_lab.png"),
        cv2.IMREAD_GRAYSCALE
    )

    y_true = mask.reshape(-1) == WATER_CLASS

    flat_image = image.reshape(-1, 3)

    y_pred = np.zeros(len(flat_image), dtype=bool)

    for start in range(0, len(flat_image), CHUNK_SIZE):

        end = min(start + CHUNK_SIZE, len(flat_image))

        features = extract_features(
            flat_image[start:end]
        )

        probabilities = model.predict_proba(
            features
        )[:, 1]

        y_pred[start:end] = (
            probabilities >= PREDICTION_THRESHOLD
        )

    TP = int(np.sum(y_true & y_pred))
    FP = int(np.sum(~y_true & y_pred))
    FN = int(np.sum(y_true & ~y_pred))
    TN = int(np.sum(~y_true & ~y_pred))

    iou = TP / (TP + FP + FN) if TP + FP + FN else 0

    dice = (
        2 * TP / (2 * TP + FP + FN)
        if 2 * TP + FP + FN else 0
    )

    precision = TP / (TP + FP) if TP + FP else 0

    recall = TP / (TP + FN) if TP + FN else 0

    accuracy = (
        (TP + TN) / (TP + TN + FP + FN)
    )

    return {
        "Image": image_id,
        "IoU": round(iou, 5),
        "Dice": round(dice, 5),
        "Precision": round(precision, 5),
        "Recall": round(recall, 5),
        "Accuracy": round(accuracy, 5),
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN
    }


validation_results = []

print("\n===== VALIDATION RESULTS =====")

for image_id in sorted(VALIDATION_IDS):

    result = evaluate_image(image_id)

    validation_results.append(result)

    print(
        f"\nImage: {result['Image']}"
        f"\nIoU: {result['IoU']}"
        f"\nDice: {result['Dice']}"
        f"\nPrecision: {result['Precision']}"
        f"\nRecall: {result['Recall']}"
        f"\nAccuracy: {result['Accuracy']}"
    )


# -------------------------------------------------
# SAVE MODEL
# -------------------------------------------------

joblib_path = MODEL_DIR / "water_logistic_model.joblib"

joblib.dump(model, joblib_path)

scaler = model.named_steps["scaler"]
classifier = model.named_steps["classifier"]

export_data = {
    "model": "Logistic Regression",
    "water_class_id": WATER_CLASS,
    "threshold": PREDICTION_THRESHOLD,
    "feature_names": FEATURE_NAMES,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "coefficients": classifier.coef_[0].tolist(),
    "intercept": float(classifier.intercept_[0])
}

json_path = MODEL_DIR / "water_model_parameters.json"

with open(json_path, "w") as f:
    json.dump(export_data, f, indent=4)


# -------------------------------------------------
# SAVE VALIDATION RESULTS
# -------------------------------------------------

csv_path = RESULT_DIR / "classifier_validation.csv"

with open(csv_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=validation_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(validation_results)


print("\n===== SAVED FILES =====")
print("Model:", joblib_path)
print("CUDA/C++ parameters:", json_path)
print("Validation report:", csv_path)

print("\nTraining and validation completed!")
