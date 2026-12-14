from pathlib import Path
import csv
import json
import random

import cv2
import numpy as np


# ============================================================
# FLOODNET U-NET: TRAINING PATCH / CLASS COVERAGE DIAGNOSTIC
# This script DOES NOT train the model or modify model weights.
# It checks how often each class appears in the patches that
# the current train_unet.py sampling strategy would provide.
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"
RESULT_DIR = ROOT / "results"

NUM_CLASSES = 10
PATCH_SIZE = 512
SIMULATED_EPOCHS = 3
RARE_CROP_PROBABILITY = 0.30
RARE_CLASSES = [7, 8]
SEED = 2027

CLASS_NAMES = [
    "Background",
    "Building Flooded",
    "Building Non-Flooded",
    "Road Flooded",
    "Road Non-Flooded",
    "Water",
    "Tree",
    "Vehicle",
    "Pool",
    "Grass",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def collect_pairs(split):
    image_dir = DATASET_DIR / split / "input_images"
    mask_dir = DATASET_DIR / split / "ground_truth"

    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(
            f"Expected folders were not found for split '{split}':\n"
            f"{image_dir}\n{mask_dir}"
        )

    pairs = []
    missing_masks = []

    for image_path in sorted(image_dir.iterdir()):
        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        mask_path = mask_dir / f"{image_path.stem}_lab.png"

        if mask_path.exists():
            pairs.append((image_path, mask_path))
        else:
            missing_masks.append(image_path.name)

    return pairs, missing_masks


def load_and_validate(image_path, mask_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    if mask is None:
        raise RuntimeError(f"Cannot read mask: {mask_path}")

    if image.shape[:2] != mask.shape:
        raise ValueError(
            f"Image-mask size mismatch for {image_path.name}: "
            f"image={image.shape[:2]}, mask={mask.shape}"
        )

    values = np.unique(mask)
    invalid = values[(values < 0) | (values >= NUM_CLASSES)]

    if len(invalid):
        raise ValueError(
            f"Unexpected label IDs in {mask_path.name}: {invalid.tolist()}. "
            f"Expected only IDs 0 to {NUM_CLASSES - 1}."
        )

    height, width = mask.shape

    if height < PATCH_SIZE or width < PATCH_SIZE:
        raise ValueError(
            f"{image_path.name} is smaller than {PATCH_SIZE}x{PATCH_SIZE}: "
            f"{width}x{height}"
        )

    return mask


def choose_training_crop(mask, rng):
    height, width = mask.shape
    selected_class = None

    # Match the current train_unet.py sampling policy:
    # 30% chance to target class 7 or 8; otherwise random crop.
    if rng.random() < RARE_CROP_PROBABILITY:
        rare_class = rng.choice(RARE_CLASSES)
        ys, xs = np.where(mask == rare_class)

        if len(xs) > 0:
            position = rng.randrange(len(xs))
            cy = int(ys[position])
            cx = int(xs[position])

            min_y = max(0, cy - PATCH_SIZE + 1)
            max_y = min(cy, height - PATCH_SIZE)
            min_x = max(0, cx - PATCH_SIZE + 1)
            max_x = min(cx, width - PATCH_SIZE)

            top = rng.randint(min_y, max_y)
            left = rng.randint(min_x, max_x)
            selected_class = rare_class
        else:
            top = rng.randint(0, height - PATCH_SIZE)
            left = rng.randint(0, width - PATCH_SIZE)
    else:
        top = rng.randint(0, height - PATCH_SIZE)
        left = rng.randint(0, width - PATCH_SIZE)

    patch = mask[
        top:top + PATCH_SIZE,
        left:left + PATCH_SIZE
    ]

    return patch, selected_class


def analyze_training(pairs):
    rng = random.Random(SEED)

    full_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    image_presence = np.zeros(NUM_CLASSES, dtype=np.int64)

    patch_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    patches_with_class = np.zeros(NUM_CLASSES, dtype=np.int64)
    targeted_crop_hits = np.zeros(NUM_CLASSES, dtype=np.int64)

    patches_seen = 0

    for epoch in range(1, SIMULATED_EPOCHS + 1):
        epoch_pairs = pairs.copy()
        rng.shuffle(epoch_pairs)

        print(f"\nSimulating training crop selection: epoch {epoch}/{SIMULATED_EPOCHS}")

        for index, (image_path, mask_path) in enumerate(epoch_pairs, start=1):
            mask = load_and_validate(image_path, mask_path)

            if epoch == 1:
                hist = np.bincount(
                    mask.reshape(-1),
                    minlength=NUM_CLASSES
                )
                full_counts += hist
                image_presence += (hist > 0).astype(np.int64)

            patch, selected_class = choose_training_crop(mask, rng)

            patch_hist = np.bincount(
                patch.reshape(-1),
                minlength=NUM_CLASSES
            )

            patch_counts += patch_hist
            patches_with_class += (patch_hist > 0).astype(np.int64)
            patches_seen += 1

            if selected_class is not None:
                targeted_crop_hits[selected_class] += 1

            if index % 250 == 0:
                print(f"  Processed {index}/{len(epoch_pairs)} images")

    return {
        "full_counts": full_counts,
        "image_presence": image_presence,
        "patch_counts": patch_counts,
        "patches_with_class": patches_with_class,
        "targeted_crop_hits": targeted_crop_hits,
        "patches_seen": patches_seen,
    }


def analyze_validation(pairs):
    full_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    image_presence = np.zeros(NUM_CLASSES, dtype=np.int64)

    print("\nAnalyzing full validation masks...")

    for index, (image_path, mask_path) in enumerate(pairs, start=1):
        mask = load_and_validate(image_path, mask_path)

        hist = np.bincount(
            mask.reshape(-1),
            minlength=NUM_CLASSES
        )

        full_counts += hist
        image_presence += (hist > 0).astype(np.int64)

        if index % 100 == 0:
            print(f"  Processed {index}/{len(pairs)} validation images")

    return full_counts, image_presence


def safe_percent(values):
    total = int(np.sum(values))
    if total == 0:
        return np.zeros_like(values, dtype=np.float64)
    return values.astype(np.float64) / total * 100.0


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n========== U-NET CLASS SAMPLING DIAGNOSTICS ==========")
    print("Project root:", ROOT)
    print("Patch size:", PATCH_SIZE)
    print("Simulated epochs:", SIMULATED_EPOCHS)
    print("Rare crop probability:", RARE_CROP_PROBABILITY)
    print("Rare crop target classes:", RARE_CLASSES)
    print("Test split will NOT be used.")

    train_pairs, train_missing = collect_pairs("train")
    val_pairs, val_missing = collect_pairs("validation")

    print("\nTraining image-mask pairs:", len(train_pairs))
    print("Training images missing masks:", len(train_missing))
    print("Validation image-mask pairs:", len(val_pairs))
    print("Validation images missing masks:", len(val_missing))

    if not train_pairs or not val_pairs:
        raise RuntimeError("Training or validation pairs were not found.")

    if len(train_pairs) != 1443:
        print("WARNING: Expected 1443 training pairs; found", len(train_pairs))

    if len(val_pairs) != 450:
        print("WARNING: Expected 450 validation pairs; found", len(val_pairs))

    train = analyze_training(train_pairs)
    val_counts, val_presence = analyze_validation(val_pairs)

    train_full_pct = safe_percent(train["full_counts"])
    train_patch_pct = safe_percent(train["patch_counts"])
    val_full_pct = safe_percent(val_counts)

    rows = []

    for class_id in range(NUM_CLASSES):
        rows.append({
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "train_full_pixels": int(train["full_counts"][class_id]),
            "train_full_percent": round(float(train_full_pct[class_id]), 5),
            "train_images_present": int(train["image_presence"][class_id]),
            "simulated_patch_pixels": int(train["patch_counts"][class_id]),
            "simulated_patch_percent": round(float(train_patch_pct[class_id]), 5),
            "patches_containing_class": int(train["patches_with_class"][class_id]),
            "patches_containing_percent": round(
                float(train["patches_with_class"][class_id] / train["patches_seen"] * 100),
                3
            ),
            "targeted_crop_hits": int(train["targeted_crop_hits"][class_id]),
            "validation_full_pixels": int(val_counts[class_id]),
            "validation_full_percent": round(float(val_full_pct[class_id]), 5),
            "validation_images_present": int(val_presence[class_id]),
        })

    csv_path = RESULT_DIR / "unet_sampling_diagnostics.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "purpose": "Diagnose class coverage under the current U-Net crop sampler",
        "model_weights_changed": False,
        "training_pairs": len(train_pairs),
        "validation_pairs": len(val_pairs),
        "simulated_epochs": SIMULATED_EPOCHS,
        "patch_size": PATCH_SIZE,
        "rare_crop_probability": RARE_CROP_PROBABILITY,
        "rare_crop_target_classes": RARE_CLASSES,
        "simulated_training_patches": int(train["patches_seen"]),
        "test_split_used": False,
        "csv_report": str(csv_path),
        "class_names": CLASS_NAMES,
    }

    json_path = RESULT_DIR / "unet_sampling_diagnostics.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== CLASS COVERAGE SUMMARY ==========")
    print(
        f"{'ID':>2}  {'CLASS':<22} "
        f"{'TRAIN %':>9} {'PATCH %':>9} "
        f"{'PATCHES %':>10} {'VAL %':>9}"
    )

    for row in rows:
        print(
            f"{row['class_id']:>2}  "
            f"{row['class_name']:<22} "
            f"{row['train_full_percent']:>8.3f}% "
            f"{row['simulated_patch_percent']:>8.3f}% "
            f"{row['patches_containing_percent']:>9.2f}% "
            f"{row['validation_full_percent']:>8.3f}%"
        )

    print("\nSaved CSV:", csv_path)
    print("Saved JSON:", json_path)
    print("\nDIAGNOSTICS COMPLETED. No model weights were changed.")


if __name__ == "__main__":
    main()
