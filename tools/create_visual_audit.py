
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

IDS = [
    "10809", "7084",
    "6349", "8899",
    "7779", "8964",
    "7373", "10169"
]

CLASS_ID = 5

W, H = 480, 360
HEADER = 35

def fit_image(img):
    h, w = img.shape[:2]

    scale = min(W / w, H / h)

    nw = int(w * scale)
    nh = int(h * scale)

    resized = cv2.resize(img, (nw, nh))

    canvas = np.zeros((H, W, 3), dtype=np.uint8)

    x = (W - nw) // 2
    y = (H - nh) // 2

    canvas[y:y+nh, x:x+nw] = resized

    return canvas

def make_panel(img, title):

    panel = np.full(
        (H + HEADER, W, 3),
        255,
        dtype=np.uint8
    )

    cv2.putText(
        panel,
        title,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        2
    )

    panel[HEADER:] = fit_image(img)

    return panel

rows = []

for image_id in IDS:

    original = cv2.imread(
        str(ROOT / "dataset/validation/input_images"
            / f"{image_id}.jpg")
    )

    gt = cv2.imread(
        str(ROOT / "dataset/validation/ground_truth"
            / f"{image_id}_lab.png"),
        cv2.IMREAD_GRAYSCALE
    )

    pred = cv2.imread(
        str(ROOT / "results/batch_25"
            / image_id / "cpu_mask.png"),
        cv2.IMREAD_GRAYSCALE
    )

    if original is None or gt is None or pred is None:
        raise FileNotFoundError(
            f"Missing file for image {image_id}"
        )

    if not (original.shape[:2] == gt.shape == pred.shape):
        raise ValueError(
            f"Dimension mismatch: {image_id}"
        )

    gt_water = gt == CLASS_ID
    predicted = pred > 0

    gt_visual = (
        gt_water.astype(np.uint8) * 255
    )

    pred_visual = (
        predicted.astype(np.uint8) * 255
    )

    # Green = correct detection
    # Red = missed water
    # Blue = false water detection

    comparison = np.zeros_like(original)

    comparison[gt_water & predicted] = (0, 255, 0)
    comparison[gt_water & ~predicted] = (0, 0, 255)
    comparison[~gt_water & predicted] = (255, 0, 0)

    overlay = cv2.addWeighted(
        original, 0.55,
        comparison, 0.45,
        0
    )

    panels = [
        make_panel(original, f"{image_id} - Original"),
        make_panel(
            cv2.cvtColor(gt_visual, cv2.COLOR_GRAY2BGR),
            "Ground Truth"
        ),
        make_panel(
            cv2.cvtColor(pred_visual, cv2.COLOR_GRAY2BGR),
            "Prediction"
        ),
        make_panel(overlay, "Error Comparison")
    ]

    rows.append(np.hstack(panels))

output = np.vstack(rows)

save_path = ROOT / "results/batch_25/visual_audit.png"

cv2.imwrite(str(save_path), output)

print("VISUAL AUDIT CREATED")
print(save_path)
