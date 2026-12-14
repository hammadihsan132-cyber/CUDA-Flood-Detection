
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "results" / "class_distribution.csv"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(exist_ok=True)

with open(CSV_PATH, "r", newline="") as f:
    rows = list(csv.DictReader(f))

train_rows = sorted(
    [r for r in rows if r["Split"] == "train"],
    key=lambda r: int(r["Class_ID"])
)

counts = np.array(
    [int(r["Pixels"]) for r in train_rows],
    dtype=np.float64
)

if len(counts) != 10 or np.any(counts <= 0):
    raise ValueError("Expected 10 classes with nonzero pixels.")

frequencies = counts / counts.sum()

weights = 1.0 / np.sqrt(frequencies)

# Normalize weights to have a mean of 1.
weights = weights / weights.mean()

result = {
    "method": "Normalized inverse square root frequency",
    "source": "Training split only",
    "num_classes": 10,
    "class_weights": weights.tolist(),
    "class_frequencies": frequencies.tolist()
}

output = MODEL_DIR / "class_weights.json"

with open(output, "w") as f:
    json.dump(result, f, indent=4)

print("\n===== FLOODNET CLASS WEIGHTS =====")

for i, weight in enumerate(weights):
    print(f"Class {i}: {weight:.4f}")

print("\nMean weight:", weights.mean())
print("Saved:", output)
