
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from test_unet_gpu import UNet
from test_floodnet_loader import FloodNetDataset

ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cuda")

NUM_CLASSES = 10
BATCH_SIZE = 2

def dice_loss(logits, targets):

    probabilities = torch.softmax(logits.float(), dim=1)

    one_hot = F.one_hot(
        targets,
        num_classes=NUM_CLASSES
    ).permute(0, 3, 1, 2).float()

    intersection = (probabilities * one_hot).sum(
        dim=(0, 2, 3)
    )

    prediction_sum = probabilities.sum(
        dim=(0, 2, 3)
    )

    target_sum = one_hot.sum(
        dim=(0, 2, 3)
    )

    dice = (
        2.0 * intersection + 1.0
    ) / (
        prediction_sum + target_sum + 1.0
    )

    return 1.0 - dice.mean()

def main():

    print("\n===== FLOODNET TRAINING STEP TEST =====")

    with open(ROOT / "models" / "class_weights.json") as f:
        weight_data = json.load(f)

    weights = torch.tensor(
        weight_data["class_weights"],
        dtype=torch.float32,
        device=DEVICE
    )

    dataset = FloodNetDataset()

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    images, masks = next(iter(loader))

    images = images.to(DEVICE)
    masks = masks.to(DEVICE)

    print("Images:", tuple(images.shape))
    print("Masks:", tuple(masks.shape))
    print("Classes:", torch.unique(masks).tolist())

    model = UNet(NUM_CLASSES).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0001
    )

    criterion = nn.CrossEntropyLoss(weight=weights)

    scaler = torch.amp.GradScaler("cuda")

    optimizer.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16
    ):

        logits = model(images)

        ce_loss = criterion(logits, masks)

    dl = dice_loss(logits, masks)

    total_loss = ce_loss.float() + 0.5 * dl

    scaler.scale(total_loss).backward()

    scaler.step(optimizer)
    scaler.update()

    torch.cuda.synchronize()

    print("\n===== LOSS RESULTS =====")
    print("Cross Entropy:", round(ce_loss.item(), 5))
    print("Dice Loss:", round(dl.item(), 5))
    print("Combined Loss:", round(total_loss.item(), 5))

    print("\n===== GPU RESULTS =====")
    print(
        "Peak VRAM:",
        round(
            torch.cuda.max_memory_allocated() / 1024**3,
            2
        ),
        "GB"
    )

    print("Forward pass: PASSED")
    print("Backward pass: PASSED")
    print("Weighted loss: PASSED")
    print("Optimizer update: PASSED")

    print("\n===== COMPLETE TRAINING STEP PASSED =====")

if __name__ == "__main__":
    main()