
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "Original image": ROOT / "dataset/train/input_images/9089.jpg",
    "Ground truth": ROOT / "dataset/train/ground_truth/9089_lab.png",
    "CPU prediction": ROOT / "results/cpu_mask.png",
    "GPU prediction": ROOT / "results/gpu_mask.png",
}


def inspect_file(name, path):
    print(f"\n===== {name} =====")
    print("Path:", path)

    if not path.exists():
        print("ERROR: File not found")
        return None

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if image is None:
        print("ERROR: Cannot read image")
        return None

    print("Shape:", image.shape)
    print("Data type:", image.dtype)

    if image.ndim == 2:
        values, counts = np.unique(
            image, return_counts=True
        )

        print("Unique pixel values:", len(values))

        for value, count in zip(values[:30], counts[:30]):
            percentage = count * 100 / image.shape[0] / image.shape[1]
            print(f"Value {value}: {count:,} pixels ({percentage:.3f}%)")

    elif image.ndim == 3 and image.shape[2] == 3:
        bgr = image.astype(np.uint32)

        packed = (
            (bgr[:, :, 0] << 16)
            | (bgr[:, :, 1] << 8)
            | bgr[:, :, 2]
        )

        values, counts = np.unique(
            packed, return_counts=True
        )

        order = np.argsort(counts)[::-1]

        print("Unique BGR colors:", len(values))
        print("Top 20 colors:")

        for index in order[:20]:
            value = int(values[index])

            b = (value >> 16) & 255
            g = (value >> 8) & 255
            r = value & 255

            percentage = counts[index] * 100 / packed.size

            print(
                f"BGR=({b},{g},{r}) "
                f"Pixels={counts[index]:,} "
                f"Percentage={percentage:.3f}%"
            )

    return image


images = {}

for name, path in FILES.items():
    images[name] = inspect_file(name, path)

print("\n===== DIMENSION CHECK =====")

for name, image in images.items():
    if image is not None:
        print(name, image.shape[:2])

cpu = images["CPU prediction"]
gpu = images["GPU prediction"]

if cpu is not None and gpu is not None:
    print("\nCPU/GPU identical:", np.array_equal(cpu, gpu))

print("\nINSPECTION COMPLETED")
