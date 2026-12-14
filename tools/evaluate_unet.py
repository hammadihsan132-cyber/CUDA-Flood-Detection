
import json
import torch

from train_unet import (
    UNet,
    collect_pairs,
    evaluate_tiled,
    NUM_CLASSES,
    DEVICE,
    MODEL_DIR,
    RESULT_DIR
)


def main():

    print("\n===== FLOODNET BASELINE EVALUATION =====")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    checkpoint = MODEL_DIR / "unet_floodnet_best.pth"

    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    # Load validation dataset
    val_pairs = collect_pairs("validation")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Validation images:", len(val_pairs))
    print("Checkpoint:", checkpoint.name)

    if len(val_pairs) != 450:
        raise RuntimeError("Expected 450 validation images")

    # Load existing trained model
    model = UNet(num_classes=NUM_CLASSES).to(DEVICE)

    state = torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    print("\nBest checkpoint loaded successfully!")
    print("Starting full validation...")

    # Evaluate all 450 images
    miou, class_ious = evaluate_tiled(
        model,
        val_pairs
    )

    report = {
        "model": "U-Net",
        "checkpoint": checkpoint.name,
        "classes": NUM_CLASSES,
        "validation_images": len(val_pairs),
        "full_validation_miou": float(miou),
        "class_iou": [
            None if not torch.isfinite(torch.tensor(x))
            else float(x)
            for x in class_ious
        ]
    }

    # Save report
    report_path = RESULT_DIR / "full_validation_report.json"

    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)

    print("\n===== FULL VALIDATION RESULTS =====")
    print("Overall mIoU:", round(miou, 5))

    for class_id, score in enumerate(class_ious):
        print(
            f"Class {class_id} IoU:",
            round(score, 5) if score is not None else "N/A"
        )

    print("\nReport saved:", report_path)
    print("\nBASELINE EVALUATION COMPLETED!")


if __name__ == "__main__":
    main()
