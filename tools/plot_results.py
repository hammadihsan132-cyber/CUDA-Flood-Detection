"""Plot benchmark results written by the CUDA Flood Detection executable."""
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt

csv_path = Path("results/performance.csv")
output_dir = Path("results/graphs")
output_dir.mkdir(parents=True, exist_ok=True)

if not csv_path.exists():
    sys.exit("Run flood_highlight.exe on at least one image first.")

data = pd.read_csv(csv_path)
if data.empty:
    sys.exit("The performance CSV contains no benchmark rows.")

data["image_size"] = data["width"].astype(str) + "x" + data["height"].astype(str)
charts = [
    ("cpu_ms", "CPU processing time", "Time (ms)", "cpu_time.png"),
    ("gpu_end_to_end_ms", "GPU end-to-end time", "Time (ms)", "gpu_total_time.png"),
    ("kernel_ms", "CUDA kernel time", "Time (ms)", "cuda_kernel_time.png"),
    ("speedup", "CPU vs GPU speedup", "Speedup (x)", "speedup.png"),
    ("mask_agreement_percent", "CPU/GPU mask agreement", "Agreement (%)", "mask_agreement.png"),
]

for column, title, ylabel, filename in charts:
    plt.figure(figsize=(9, 5))
    plt.bar(data["image_size"], data[column])
    plt.title(title)
    plt.xlabel("Image resolution")
    plt.ylabel(ylabel)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=160)
    plt.close()

print(f"Graphs saved in: {output_dir.resolve()}")
