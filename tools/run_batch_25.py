
from pathlib import Path
import csv
import json
import os
import shutil
import subprocess
import statistics

import cv2
import numpy as np


# =====================================================
# PROJECT CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parents[1]

# Set FLOOD_EXE to point at the executable of the current CMake build, e.g.
#   build/windows-nmake-cuda/flood_highlight.exe
EXE = Path(os.environ["FLOOD_EXE"]) if os.environ.get("FLOOD_EXE") else (
    ROOT / "build-nmake" / "flood_highlight.exe")

SAMPLES_CSV = (
    ROOT / "results" / "selected_water_test_samples.csv"
)

MASK_DIR = (
    ROOT / "dataset" / "validation" / "ground_truth"
)

BATCH_DIR = ROOT / "results" / "batch_25"

CLASS_ID = 5

EXPECTED_OUTPUTS = [
    "cpu_mask.png",
    "gpu_mask.png",
    "cpu_highlighted.png",
    "gpu_highlighted.png",
    "performance.csv"
]


# =====================================================
# METRICS
# =====================================================

def safe_ratio(numerator, denominator):

    if denominator == 0:
        return None

    return float(numerator / denominator)


def calculate_metrics(prediction, ground_truth):

    tp = int(np.count_nonzero(prediction & ground_truth))
    fp = int(np.count_nonzero(prediction & ~ground_truth))
    fn = int(np.count_nonzero(~prediction & ground_truth))
    tn = int(np.count_nonzero(~prediction & ~ground_truth))

    total = tp + fp + fn + tn

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,

        "precision": safe_ratio(tp, tp + fp),
        "recall": safe_ratio(tp, tp + fn),

        "f1": safe_ratio(
            2 * tp,
            2 * tp + fp + fn
        ),

        "iou": safe_ratio(
            tp,
            tp + fp + fn
        ),

        "specificity": safe_ratio(
            tn,
            tn + fp
        ),

        "pixel_accuracy": safe_ratio(
            tp + tn,
            total
        )
    }


def calculate_macro_metrics(records, prefix):

    result = {}

    for metric in [
        "iou",
        "precision",
        "recall",
        "f1",
        "specificity",
        "pixel_accuracy"
    ]:

        values = [
            row[f"{prefix}_{metric}"]
            for row in records
            if row[f"{prefix}_{metric}"] is not None
        ]

        result[metric] = (
            statistics.mean(values)
            if values else None
        )

        result[metric + "_defined_images"] = len(values)

    return result


def calculate_pooled_metrics(records, prefix):

    counts = {}

    for key in ["tp", "fp", "fn", "tn"]:

        counts[key] = sum(
            int(row[f"{prefix}_{key}"])
            for row in records
        )

    total = sum(counts.values())

    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]
    tn = counts["tn"]

    return {
        **counts,

        "precision": safe_ratio(tp, tp + fp),
        "recall": safe_ratio(tp, tp + fn),

        "f1": safe_ratio(
            2 * tp,
            2 * tp + fp + fn
        ),

        "iou": safe_ratio(
            tp,
            tp + fp + fn
        ),

        "specificity": safe_ratio(
            tn,
            tn + fp
        ),

        "pixel_accuracy": safe_ratio(
            tp + tn,
            total
        )
    }


# =====================================================
# PERFORMANCE READING
# =====================================================

def read_performance(path):

    with open(path, newline="") as f:

        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError(
            f"Empty performance CSV: {path}"
        )

    return rows[-1]


# =====================================================
# MAIN
# =====================================================

def main():

    print("\n========================================")
    print(" FLOODNET 25-IMAGE CUDA EVALUATION")
    print("========================================")

    if not EXE.exists():
        raise FileNotFoundError(EXE)

    if not SAMPLES_CSV.exists():
        raise FileNotFoundError(SAMPLES_CSV)

    BATCH_DIR.mkdir(parents=True, exist_ok=True)

    with open(SAMPLES_CSV, newline="") as f:
        samples = list(csv.DictReader(f))

    print("Selected images:", len(samples))
    print("Ground-truth Water class ID:", CLASS_ID)

    # Add required DLL locations.
    env = os.environ.copy()

    dll_dirs = [
        Path(r"D:\Download\opencv\build\x64\vc16\bin"),
        Path(
            r"C:\Program Files\NVIDIA GPU Computing Toolkit"
            r"\CUDA\v12.6\bin"
        )
    ]

    env["PATH"] = os.pathsep.join(
        [str(p) for p in dll_dirs if p.exists()]
        + [env.get("PATH", "")]
    )

    records = []

    for index, sample in enumerate(samples, 1):

        image_id = sample["image"]

        image_path = Path(sample["image_path"])

        if not image_path.is_absolute():
            image_path = ROOT / image_path

        gt_path = MASK_DIR / f"{image_id}_lab.png"

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        if not gt_path.exists():
            raise FileNotFoundError(gt_path)

        output_dir = BATCH_DIR / image_id

        print("\n----------------------------------------")
        print(f"[{index}/{len(samples)}] Image: {image_id}")
        print("----------------------------------------")

        # Check whether previous processing is complete.
        complete = (
            output_dir.exists()
            and all(
                (output_dir / name).is_file()
                for name in EXPECTED_OUTPUTS
            )
        )

        if complete:

            print("Existing complete outputs found. Skipping execution.")

        else:

            # Remove incomplete previous outputs.
            if output_dir.exists():
                shutil.rmtree(output_dir)

            output_dir.mkdir(parents=True)

            command = [
                str(EXE),
                str(image_path),
                "0",
                str(output_dir)
            ]

            result = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True
            )

            log = (
                result.stdout
                + "\n"
                + result.stderr
            )

            (output_dir / "run.log").write_text(
                log,
                encoding="utf-8"
            )

            print(result.stdout)

            if result.returncode != 0:
                raise RuntimeError(
                    f"Execution failed for image {image_id}.\n"
                    f"{result.stderr}"
                )

        # Load prediction masks.
        cpu_mask = cv2.imread(
            str(output_dir / "cpu_mask.png"),
            cv2.IMREAD_GRAYSCALE
        )

        gpu_mask = cv2.imread(
            str(output_dir / "gpu_mask.png"),
            cv2.IMREAD_GRAYSCALE
        )

        ground_truth = cv2.imread(
            str(gt_path),
            cv2.IMREAD_GRAYSCALE
        )

        if cpu_mask is None or gpu_mask is None:
            raise RuntimeError(
                f"Prediction mask missing for {image_id}"
            )

        if ground_truth is None:
            raise RuntimeError(
                f"Ground truth unreadable for {image_id}"
            )

        # Never resize masks silently.
        if not (
            cpu_mask.shape
            == gpu_mask.shape
            == ground_truth.shape
        ):

            raise RuntimeError(
                f"Dimension mismatch for {image_id}: "
                f"CPU={cpu_mask.shape}, "
                f"GPU={gpu_mask.shape}, "
                f"GT={ground_truth.shape}"
            )

        # Ground truth: Water class only.
        gt_binary = ground_truth == CLASS_ID

        cpu_binary = cpu_mask > 0
        gpu_binary = gpu_mask > 0

        cpu_metrics = calculate_metrics(
            cpu_binary,
            gt_binary
        )

        gpu_metrics = calculate_metrics(
            gpu_binary,
            gt_binary
        )

        agreement = float(
            np.mean(cpu_binary == gpu_binary) * 100
        )

        gt_percent = float(gt_binary.mean() * 100)

        cpu_percent = float(cpu_binary.mean() * 100)

        gpu_percent = float(gpu_binary.mean() * 100)

        performance = read_performance(
            output_dir / "performance.csv"
        )

        row = {
            "image": image_id,

            "water_gt_percent": gt_percent,
            "cpu_predicted_water_percent": cpu_percent,
            "gpu_predicted_water_percent": gpu_percent,

            "cpu_gpu_agreement_percent": agreement,

            "cpu_time_ms": performance["cpu_ms"],
            "gpu_h2d_ms": performance["h2d_ms"],
            "gpu_kernel_ms": performance["kernel_ms"],
            "gpu_d2h_ms": performance["d2h_ms"],
            "gpu_total_ms": performance["gpu_end_to_end_ms"],
            "speedup": performance["speedup"]
        }

        for key, value in cpu_metrics.items():
            row["cpu_" + key] = value

        for key, value in gpu_metrics.items():
            row["gpu_" + key] = value

        records.append(row)

        print(f"Ground truth water: {gt_percent:.4f}%")
        print(f"CPU predicted water: {cpu_percent:.4f}%")
        print(f"GPU predicted water: {gpu_percent:.4f}%")
        print(f"CPU/GPU agreement: {agreement:.4f}%")
        print(f"CPU IoU: {cpu_metrics['iou']}")
        print(f"GPU IoU: {gpu_metrics['iou']}")

    # =================================================
    # SAVE PER-IMAGE REPORT
    # =================================================

    accuracy_csv = BATCH_DIR / "accuracy_report.csv"

    with open(
        accuracy_csv,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=records[0].keys()
        )

        writer.writeheader()
        writer.writerows(records)

    # =================================================
    # AGGREGATE RESULTS
    # =================================================

    cpu_pooled = calculate_pooled_metrics(
        records,
        "cpu"
    )

    gpu_pooled = calculate_pooled_metrics(
        records,
        "gpu"
    )

    cpu_macro = calculate_macro_metrics(
        records,
        "cpu"
    )

    gpu_macro = calculate_macro_metrics(
        records,
        "gpu"
    )

    negative = [
        row for row in records
        if row["water_gt_percent"] == 0
    ]

    negative_summary = {
        "negative_control_images": len(negative),

        "images_with_false_positive_water": sum(
            row["cpu_fp"] > 0
            for row in negative
        ),

        "mean_predicted_water_percent": (
            statistics.mean(
                row["cpu_predicted_water_percent"]
                for row in negative
            )
            if negative else None
        )
    }

    summary = {
        "project": "CUDA Flood Region Highlighting",
        "dataset": "FloodNet validation",
        "evaluated_images": len(records),
        "ground_truth_class_id": CLASS_ID,

        "cpu_pooled_pixel_metrics": cpu_pooled,
        "gpu_pooled_pixel_metrics": gpu_pooled,

        "cpu_macro_image_metrics": cpu_macro,
        "gpu_macro_image_metrics": gpu_macro,

        "negative_control_analysis": negative_summary,

        "mean_cpu_gpu_agreement_percent": statistics.mean(
            row["cpu_gpu_agreement_percent"]
            for row in records
        ),

        "mean_cpu_time_ms": statistics.mean(
            float(row["cpu_time_ms"])
            for row in records
        ),

        "mean_gpu_end_to_end_ms": statistics.mean(
            float(row["gpu_total_ms"])
            for row in records
        ),

        "mean_speedup": statistics.mean(
            float(row["speedup"])
            for row in records
        )
    }

    summary_path = BATCH_DIR / "summary.json"

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)

    # =================================================
    # FINAL REPORT
    # =================================================

    print("\n========================================")
    print(" FINAL 25-IMAGE EVALUATION")
    print("========================================")

    print("Images evaluated:", len(records))

    print("\nCPU POOLED METRICS")
    for key, value in cpu_pooled.items():
        print(f"{key}: {value}")

    print("\nGPU POOLED METRICS")
    for key, value in gpu_pooled.items():
        print(f"{key}: {value}")

    print("\nNEGATIVE CONTROL")
    for key, value in negative_summary.items():
        print(f"{key}: {value}")

    print("\nCPU/GPU agreement:",
          summary["mean_cpu_gpu_agreement_percent"])

    print("Mean speedup:", summary["mean_speedup"])

    print("\nSaved reports:")
    print(accuracy_csv)
    print(summary_path)

    print("\n25-IMAGE EVALUATION COMPLETED!")


if __name__ == "__main__":
    main()
