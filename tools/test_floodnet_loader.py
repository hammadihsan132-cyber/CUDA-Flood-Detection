
from pathlib import Path
import cv2
import numpy as np
import random
import torch

from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "dataset" / "train" / "input_images"
MASK_DIR = ROOT / "dataset" / "train" / "ground_truth"

PATCH_SIZE = 512


class FloodNetDataset(Dataset):

    def __init__(self):

        self.pairs = []

        for image_path in sorted(IMAGE_DIR.iterdir()):

            if image_path.suffix.lower() not in {
                ".jpg", ".jpeg", ".png"
            }:
                continue

            mask_path = MASK_DIR / (
                image_path.stem + "_lab.png"
            )

            if mask_path.exists():
                self.pairs.append(
                    (image_path, mask_path)
                )

        print("Valid training pairs:", len(self.pairs))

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
            raise RuntimeError("Image or mask loading failed")

        if image.shape[:2] != mask.shape:
            raise ValueError("Image-mask dimension mismatch")

        height, width = mask.shape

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

        # Convert BGR to RGB.
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Random horizontal flip.
        if random.random() < 0.5:
            image = np.flip(image, axis=1)
            mask = np.flip(mask, axis=1)

        # Random vertical flip.
        if random.random() < 0.5:
            image = np.flip(image, axis=0)
            mask = np.flip(mask, axis=0)

        image = np.ascontiguousarray(image)
        mask = np.ascontiguousarray(mask)

        image = torch.from_numpy(
            image.transpose(2, 0, 1)
        ).float() / 255.0

        mask = torch.from_numpy(
            mask.astype(np.int64)
        )

        return image, mask


def main():

    print("\n===== FLOODNET DATALOADER TEST =====")

    dataset = FloodNetDataset()

    if len(dataset) == 0:
        raise RuntimeError("No valid image-mask pairs found")

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    images, masks = next(iter(loader))

    print("\n===== BATCH INFORMATION =====")

    print("Images shape:", tuple(images.shape))
    print("Masks shape:", tuple(masks.shape))

    print("Image minimum:", images.min().item())
    print("Image maximum:", images.max().item())

    print("Mask minimum:", masks.min().item())
    print("Mask maximum:", masks.max().item())

    print(
        "Classes in batch:",
        torch.unique(masks).tolist()
    )

    assert images.shape == (2, 3, 512, 512)
    assert masks.shape == (2, 512, 512)

    assert masks.min() >= 0
    assert masks.max() <= 9

    if torch.cuda.is_available():

        images_gpu = images.to("cuda")
        masks_gpu = masks.to("cuda")

        print("\nGPU transfer: PASSED")
        print("GPU image shape:", tuple(images_gpu.shape))
        print("GPU mask shape:", tuple(masks_gpu.shape))

    print("\nDATALOADER TEST: PASSED")


if __name__ == "__main__":
    main()
