
from pathlib import Path
import cv2
import numpy as np
import csv

ROOT = Path(__file__).resolve().parents[1]

IMAGE_ID = "6279"
WATER_CLASS_ID = 5

gt_path = ROOT / "dataset" / "ground_truth" / f"{IMAGE_ID}_lab.png"
results = ROOT / "results"

gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)

if gt is None:
    raise FileNotFoundError(f"Ground truth not found: {gt_path}")


def calculate_metrics(prediction_path):
    pred = cv2.imread(str(prediction_path), cv2.IMREAD_GRAYSCALE)

    if pred is None:
        raise FileNotFoundError(
            f"Prediction not found: {prediction_path}"
        )

    # Resize ground truth to prediction dimensions.
    # Nearest-neighbor preserves class IDs.
    if gt.shape != pred.shape:
        resized_gt = cv2.resize(
            gt,
            (pred.shape[1], pred.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )
    else:
        resized_gt = gt

    # Ground truth: class 5 represents water.
    y_true = resized_gt == WATER_CLASS_ID

    # Predicted mask: non-zero pixels are detected regions.
    y_pred = pred > 0

    TP = int(np.sum(y_true & y_pred))
    TN = int(np.sum(~y_true & ~y_pred))
    FP = int(np.sum(~y_true & y_pred))
    FN = int(np.sum(y_true & ~y_pred))

    iou = TP / (TP + FP + FN) if TP + FP + FN else 0
    dice = (2 * TP) / (2 * TP + FP + FN) if 2 * TP + FP + FN else 0
    precision = TP / (TP + FP) if TP + FP else 0
    recall = TP / (TP + FN) if TP + FN else 0
    accuracy = (TP + TN) / (TP + TN + FP + FN)

    return {
        "Method": prediction_path.stem,
        "Ground_Truth_Water_Percent": round(
            100 * np.mean(y_true), 3
        ),
        "Predicted_Water_Percent": round(
            100 * np.mean(y_pred), 3
        ),
        "IoU": round(iou, 4),
        "Dice": round(dice, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "Accuracy": round(accuracy, 4),
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN
    }


cpu = calculate_metrics(results / "cpu_mask.png")
gpu = calculate_metrics(results / "gpu_mask.png")

print("\n===== FLOODNET WATER DETECTION EVALUATION =====")
print("Image:", IMAGE_ID)
print("Ground-truth water class:", WATER_CLASS_ID)

for result in [cpu, gpu]:
    print("\nMethod:", result["Method"])

    for key, value in result.items():
        if key != "Method":
            print(f"{key}: {value}")

csv_path = results / f"{IMAGE_ID}_accuracy.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=cpu.keys())
    writer.writeheader()
    writer.writerows([cpu, gpu])

print("\nEvaluation saved:", csv_path)
