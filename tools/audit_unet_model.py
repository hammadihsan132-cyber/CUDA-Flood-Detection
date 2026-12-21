#!/usr/bin/env python3
"""Audit of the existing FloodNet U-Net (separate from the CUDA image-processing benchmark).

Recomputes per-class IoU / precision / recall / mIoU / pixel accuracy from the stored
confusion matrix (results/legacy/unet_confusion_matrix.csv, rows = ground truth, columns =
prediction), cross-checks them against the values stored by the original evaluation,
summarises the training history and fingerprints the checkpoint. Needs only pandas/numpy.
"""
import hashlib, json, zipfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / "results" / "legacy"
NAMES = ["Background", "Building Flooded", "Building Non-Flooded", "Road Flooded", "Road Non-Flooded",
         "Water", "Tree", "Vehicle", "Pool", "Grass"]   # label mapping used by tools/diagnose_unet_sampling.py

def main():
    cm = pd.read_csv(L / "unet_confusion_matrix.csv", index_col=0).to_numpy(dtype=np.float64)
    tp = np.diag(cm); gt = cm.sum(1); pred = cm.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = tp / (gt + pred - tp); prec = tp / pred; rec = tp / gt
    stored = json.loads((L / "full_validation_report.json").read_text())
    diag = pd.read_csv(L / "unet_class_diagnostics.csv")
    hist = pd.read_csv(L / "training_history.csv")
    ckpt = ROOT / "models" / "unet_floodnet_best.pth"
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    members = zipfile.ZipFile(ckpt).namelist() if zipfile.is_zipfile(ckpt) else []
    out = {
        "classes": [dict(id=i, name=NAMES[i], gt_pixels=int(gt[i]), predicted_pixels=int(pred[i]), iou=float(iou[i]),
                         precision=None if pred[i] == 0 else float(prec[i]), recall=float(rec[i])) for i in range(10)],
        "miou_recomputed": float(np.nanmean(iou)), "miou_stored": stored["full_validation_miou"],
        "miou_without_never_predicted_classes": float(np.nanmean(iou[pred > 0])),
        "pixel_accuracy": float(tp.sum() / cm.sum()), "validation_pixels": int(cm.sum()), "validation_images": stored["validation_images"],
        "max_abs_iou_difference_vs_stored": float(np.abs(iou - np.array(stored["class_iou"])).max()),
        "classes_never_predicted": [NAMES[i] for i in range(10) if pred[i] == 0],
        "training": {"epochs_logged": int(len(hist)), "best_epoch": int(hist.Validation_mIoU.idxmax() + 1),
                     "best_val_miou_during_training": float(hist.Validation_mIoU.max()),
                     "final_train_loss": float(hist.Train_Loss.iloc[-1]),
                     "note": "per-epoch validation used a 20-image subset (VAL_IMAGES_PER_EPOCH=20 in tools/train_unet.py); the full 450-image validation mIoU is the figure above"},
        "checkpoint": {"file": "models/unet_floodnet_best.pth", "bytes": ckpt.stat().st_size, "sha256": sha, "zip_members": len(members)},
        "architecture": "U-Net, 4 down/4 up levels, DoubleConv(Conv3x3-BN-ReLU)x2, channels 32-64-128-256-512, ConvTranspose2d upsampling, 1x1 output conv, 10 classes",
        "training_setup": "AdamW lr 1e-4 wd 1e-4, ReduceLROnPlateau(0.5, patience 2), CE(class weights = normalised inverse sqrt frequency, train split) + 0.5 * Dice, AMP, 512x512 random crops (30 % rare-class crops), batch 2, max 10 epochs, early stopping patience 4, seed 42",
        "water_class_id": 5,
    }
    (ROOT / "results" / "unet_audit.json").write_text(json.dumps(out, indent=2))
    md = ["# U-Net audit (FloodNet, 10 classes)", "", "Recomputed from `results/legacy/unet_confusion_matrix.csv`.", "",
          f"- mIoU (recomputed) = **{out['miou_recomputed']:.4f}**  (stored: {out['miou_stored']:.4f}); max per-class IoU difference {out['max_abs_iou_difference_vs_stored']:.1e}",
          f"- pixel accuracy = {100*out['pixel_accuracy']:.1f} % over {out['validation_pixels']:,} validation pixels ({out['validation_images']} images)",
          f"- classes never predicted: {', '.join(out['classes_never_predicted'])}",
          f"- checkpoint sha256 `{sha}` ({out['checkpoint']['bytes']:,} bytes)", "",
          "| id | class | GT pixels | IoU | precision | recall |", "|---|---|---|---|---|---|"]
    for c in out["classes"]:
        p = "n/a" if c["precision"] is None else f"{c['precision']:.3f}"
        md.append(f"| {c['id']} | {c['name']} | {c['gt_pixels']:,} | {c['iou']:.3f} | {p} | {c['recall']:.3f} |")
    (ROOT / "results" / "unet_audit.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

if __name__ == "__main__":
    main()
