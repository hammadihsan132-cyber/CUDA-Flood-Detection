
from pathlib import Path
import random
import json
import csv

import cv2
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader


# =====================================================
# PROJECT CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

NUM_CLASSES = 10
PATCH_SIZE = 512
BATCH_SIZE = 2

MAX_EPOCHS = 10
LEARNING_RATE = 0.0001

DICE_WEIGHT = 0.5
RARE_CROP_PROBABILITY = 0.30

VAL_IMAGES_PER_EPOCH = 20
EARLY_STOPPING_PATIENCE = 4

DEVICE = torch.device("cuda")

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = True


# =====================================================
# COLLECT IMAGE-MASK PAIRS
# =====================================================

def collect_pairs(split):

    image_dir = DATASET_DIR / split / "input_images"
    mask_dir = DATASET_DIR / split / "ground_truth"

    pairs = []

    for image_path in sorted(image_dir.iterdir()):

        if image_path.suffix.lower() not in {
            ".jpg", ".jpeg", ".png"
        }:
            continue

        mask_path = mask_dir / (
            image_path.stem + "_lab.png"
        )

        if mask_path.exists():
            pairs.append((image_path, mask_path))

    return pairs


# =====================================================
# FLOODNET TRAINING DATASET
# =====================================================

class FloodNetDataset(Dataset):

    def __init__(self, pairs):

        self.pairs = pairs

    def __len__(self):

        return len(self.pairs)

    def __getitem__(self, index):

        image_path, mask_path = self.pairs[index]

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR
        )

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None or mask is None:
            raise RuntimeError(
                f"Cannot load {image_path.name}"
            )

        if image.shape[:2] != mask.shape:
            raise ValueError(
                f"Image-mask mismatch: {image_path.name}"
            )

        height, width = mask.shape

        if height < PATCH_SIZE or width < PATCH_SIZE:
            raise ValueError("Image smaller than patch size")

        # ---------------------------------------------
        # Random crop with occasional rare-class focus
        # ---------------------------------------------

        selected = False

        if random.random() < RARE_CROP_PROBABILITY:

            rare_class = random.choice([7, 8])

            ys, xs = np.where(mask == rare_class)

            if len(xs) > 0:

                position = random.randrange(len(xs))

                cy = int(ys[position])
                cx = int(xs[position])

                min_y = max(0, cy - PATCH_SIZE + 1)
                max_y = min(cy, height - PATCH_SIZE)

                min_x = max(0, cx - PATCH_SIZE + 1)
                max_x = min(cx, width - PATCH_SIZE)

                top = random.randint(min_y, max_y)
                left = random.randint(min_x, max_x)

                selected = True

        if not selected:

            top = random.randint(
                0, height - PATCH_SIZE
            )

            left = random.randint(
                0, width - PATCH_SIZE
            )

        image = image[
            top:top + PATCH_SIZE,
            left:left + PATCH_SIZE
        ]

        mask = mask[
            top:top + PATCH_SIZE,
            left:left + PATCH_SIZE
        ]

        # ---------------------------------------------
        # Augmentation
        # ---------------------------------------------

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        if random.random() < 0.5:

            image = image[:, ::-1]
            mask = mask[:, ::-1]

        if random.random() < 0.5:

            image = image[::-1, :]
            mask = mask[::-1, :]

        image = np.ascontiguousarray(image)
        mask = np.ascontiguousarray(mask)

        if mask.min() < 0 or mask.max() >= NUM_CLASSES:
            raise ValueError("Invalid segmentation class ID")

        image = torch.from_numpy(
            image.transpose(2, 0, 1)
        ).float() / 255.0

        mask = torch.from_numpy(
            mask.astype(np.int64)
        )

        return image, mask


# =====================================================
# U-NET ARCHITECTURE
# =====================================================

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels, out_channels,
                3, padding=1, bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels, out_channels,
                3, padding=1, bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        return self.block(x)


class UNet(nn.Module):

    def __init__(self, num_classes=10):

        super().__init__()

        self.pool = nn.MaxPool2d(2)

        self.enc1 = DoubleConv(3, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)
        self.enc4 = DoubleConv(128, 256)

        self.bottleneck = DoubleConv(256, 512)

        self.up4 = nn.ConvTranspose2d(
            512, 256, 2, stride=2
        )

        self.dec4 = DoubleConv(512, 256)

        self.up3 = nn.ConvTranspose2d(
            256, 128, 2, stride=2
        )

        self.dec3 = DoubleConv(256, 128)

        self.up2 = nn.ConvTranspose2d(
            128, 64, 2, stride=2
        )

        self.dec2 = DoubleConv(128, 64)

        self.up1 = nn.ConvTranspose2d(
            64, 32, 2, stride=2
        )

        self.dec1 = DoubleConv(64, 32)

        self.output = nn.Conv2d(
            32, num_classes, 1
        )

    def forward(self, x):

        e1 = self.enc1(x)

        e2 = self.enc2(
            self.pool(e1)
        )

        e3 = self.enc3(
            self.pool(e2)
        )

        e4 = self.enc4(
            self.pool(e3)
        )

        b = self.bottleneck(
            self.pool(e4)
        )

        d4 = self.dec4(
            torch.cat([self.up4(b), e4], dim=1)
        )

        d3 = self.dec3(
            torch.cat([self.up3(d4), e3], dim=1)
        )

        d2 = self.dec2(
            torch.cat([self.up2(d3), e2], dim=1)
        )

        d1 = self.dec1(
            torch.cat([self.up1(d2), e1], dim=1)
        )

        return self.output(d1)


# =====================================================
# DICE LOSS
# =====================================================

def dice_loss(logits, targets):

    probabilities = torch.softmax(
        logits.float(), dim=1
    )

    one_hot = F.one_hot(
        targets,
        num_classes=NUM_CLASSES
    ).permute(0, 3, 1, 2).float()

    intersection = (
        probabilities * one_hot
    ).sum(dim=(0, 2, 3))

    prediction_sum = probabilities.sum(
        dim=(0, 2, 3)
    )

    target_sum = one_hot.sum(
        dim=(0, 2, 3)
    )

    dice = (
        2 * intersection + 1.0
    ) / (
        prediction_sum + target_sum + 1.0
    )

    present_classes = target_sum > 0

    return 1.0 - dice[present_classes].mean()


# =====================================================
# FULL-TILE VALIDATION
# =====================================================

def evaluate_tiled(model, pairs):

    model.eval()

    confusion = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64
    )

    with torch.inference_mode():

        for image_path, mask_path in pairs:

            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_COLOR
            )

            mask = cv2.imread(
                str(mask_path),
                cv2.IMREAD_GRAYSCALE
            )

            if image is None or mask is None:
                raise RuntimeError("Validation loading failed")

            image = cv2.cvtColor(
                image, cv2.COLOR_BGR2RGB
            )

            h, w = mask.shape

            pad_h = (
                PATCH_SIZE - h % PATCH_SIZE
            ) % PATCH_SIZE

            pad_w = (
                PATCH_SIZE - w % PATCH_SIZE
            ) % PATCH_SIZE

            image = cv2.copyMakeBorder(
                image, 0, pad_h, 0, pad_w,
                cv2.BORDER_REFLECT_101
            )

            mask = cv2.copyMakeBorder(
                mask, 0, pad_h, 0, pad_w,
                cv2.BORDER_CONSTANT,
                value=255
            )

            patches = []
            targets = []

            for y in range(0, image.shape[0], PATCH_SIZE):

                for x in range(0, image.shape[1], PATCH_SIZE):

                    patch = image[
                        y:y + PATCH_SIZE,
                        x:x + PATCH_SIZE
                    ]

                    target = mask[
                        y:y + PATCH_SIZE,
                        x:x + PATCH_SIZE
                    ]

                    patches.append(
                        np.ascontiguousarray(
                            patch.transpose(2, 0, 1)
                        )
                    )

                    targets.append(target)

            for start in range(0, len(patches), BATCH_SIZE):

                batch = np.stack(
                    patches[start:start + BATCH_SIZE]
                )

                images = torch.from_numpy(
                    batch
                ).to(DEVICE, non_blocking=True)

                images = images.float().div_(255.0)

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                ):

                    logits = model(images)

                predictions = (
                    logits.argmax(dim=1)
                    .cpu()
                    .numpy()
                )

                target_batch = targets[
                    start:start + BATCH_SIZE
                ]

                for target, prediction in zip(
                    target_batch, predictions
                ):

                    valid = target != 255

                    encoded = (
                        target[valid].astype(np.int64)
                        * NUM_CLASSES
                        + prediction[valid].astype(np.int64)
                    )

                    confusion += np.bincount(
                        encoded,
                        minlength=NUM_CLASSES ** 2
                    ).reshape(
                        NUM_CLASSES, NUM_CLASSES
                    )

    intersection = np.diag(confusion)

    union = (
        confusion.sum(axis=1)
        + confusion.sum(axis=0)
        - intersection
    )

    ious = np.full(
        NUM_CLASSES, np.nan
    )

    np.divide(
        intersection,
        union,
        out=ious,
        where=union > 0
    )

    miou = float(np.nanmean(ious))

    return miou, ious.tolist()


# =====================================================
# MAIN TRAINING
# =====================================================

def main():

    print("\n===== FLOODNET FULL TRAINING =====")

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA is unavailable")

    print("GPU:", torch.cuda.get_device_name(0))

    train_pairs = collect_pairs("train")
    val_pairs = collect_pairs("validation")

    print("Training pairs:", len(train_pairs))
    print("Validation pairs:", len(val_pairs))

    if len(train_pairs) != 1443:
        raise RuntimeError(
            "Unexpected training pair count"
        )

    if len(val_pairs) != 450:
        raise RuntimeError(
            "Unexpected validation pair count"
        )

    # ---------------------------------------------
    # Load training class weights
    # ---------------------------------------------

    with open(
        MODEL_DIR / "class_weights.json"
    ) as f:

        weight_data = json.load(f)

    weights = torch.tensor(
        weight_data["class_weights"],
        dtype=torch.float32,
        device=DEVICE
    )

    if len(weights) != NUM_CLASSES:
        raise ValueError("Invalid class weights")

    # ---------------------------------------------
    # DataLoader
    # ---------------------------------------------

    train_dataset = FloodNetDataset(
        train_pairs
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    # Fixed validation subset for epoch monitoring.
    rng = random.Random(2026)

    val_subset = rng.sample(
        val_pairs,
        min(VAL_IMAGES_PER_EPOCH, len(val_pairs))
    )

    print("Validation subset:", len(val_subset))

    # ---------------------------------------------
    # Model and optimizer
    # ---------------------------------------------

    model = UNet(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Model parameters:", f"{parameters:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    criterion = nn.CrossEntropyLoss(
        weight=weights
    )

    scaler = torch.amp.GradScaler("cuda")

    # ---------------------------------------------
    # Output files
    # ---------------------------------------------

    best_path = MODEL_DIR / "unet_floodnet_best.pth"
    last_path = MODEL_DIR / "unet_floodnet_last.pth"

    history_path = RESULT_DIR / "training_history.csv"

    history = []

    best_miou = -1.0
    bad_epochs = 0

    # =============================================
    # EPOCH LOOP
    # =============================================

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        total_loss = 0.0

        print("\n" + "=" * 55)
        print(f"EPOCH {epoch}/{MAX_EPOCHS}")
        print("=" * 55)

        for step, (images, masks) in enumerate(
            train_loader, start=1
        ):

            images = images.to(
                DEVICE, non_blocking=True
            )

            masks = masks.to(
                DEVICE, non_blocking=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                logits = model(images)

                ce = criterion(
                    logits.float(), masks
                )

                dl = dice_loss(
                    logits.float(), masks
                )

                loss = ce + DICE_WEIGHT * dl

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

            if step % 100 == 0:

                print(
                    f"Step {step}/{len(train_loader)} "
                    f"| Loss: {loss.item():.4f}"
                )

        average_loss = (
            total_loss / len(train_loader)
        )

        # -----------------------------------------
        # Validation on fixed 20-image subset
        # -----------------------------------------

        val_miou, class_ious = evaluate_tiled(
            model, val_subset
        )

        scheduler.step(val_miou)

        current_lr = optimizer.param_groups[0]["lr"]

        print("\nTRAIN LOSS:", round(average_loss, 5))
        print("VALIDATION mIoU:", round(val_miou, 5))
        print("LEARNING RATE:", current_lr)

        print("PER-CLASS IoU:")

        for class_id, score in enumerate(class_ious):

            if np.isfinite(score):

                print(
                    f"Class {class_id}: {score:.4f}"
                )

        history.append({
            "Epoch": epoch,
            "Train_Loss": average_loss,
            "Validation_mIoU": val_miou,
            "Learning_Rate": current_lr
        })

        with open(
            history_path, "w", newline=""
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "Epoch",
                    "Train_Loss",
                    "Validation_mIoU",
                    "Learning_Rate"
                ]
            )

            writer.writeheader()
            writer.writerows(history)

        # Save latest model every epoch.
        torch.save(
            model.state_dict(),
            last_path
        )

        # Save best model.
        if val_miou > best_miou:

            best_miou = val_miou
            bad_epochs = 0

            torch.save(
                model.state_dict(),
                best_path
            )

            print("BEST MODEL SAVED!")

        else:

            bad_epochs += 1

        if bad_epochs >= EARLY_STOPPING_PATIENCE:

            print("\nEARLY STOPPING ACTIVATED")
            break

    # =============================================
    # FINAL FULL VALIDATION
    # =============================================

    print("\n===== FULL VALIDATION =====")

    model.load_state_dict(
        torch.load(
            best_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    full_miou, full_ious = evaluate_tiled(
        model, val_pairs
    )

    report = {
        "model": "U-Net",
        "classes": NUM_CLASSES,
        "validation_images": len(val_pairs),
        "best_subset_miou": best_miou,
        "full_validation_miou": full_miou,
        "class_iou": [
            None if not np.isfinite(x)
            else float(x)
            for x in full_ious
        ]
    }

    report_path = (
        RESULT_DIR / "full_validation_report.json"
    )

    with open(report_path, "w") as f:

        json.dump(report, f, indent=4)

    print("FULL VALIDATION mIoU:", round(full_miou, 5))

    for class_id, score in enumerate(full_ious):

        print(
            f"Class {class_id} IoU:",
            round(score, 5) if np.isfinite(score) else "N/A"
        )

    print("\n===== TRAINING COMPLETED =====")

    print("Best model:", best_path)
    print("Last model:", last_path)
    print("Training history:", history_path)
    print("Full validation report:", report_path)

    print("\nTest dataset was NOT used.")


if __name__ == "__main__":
    main()
