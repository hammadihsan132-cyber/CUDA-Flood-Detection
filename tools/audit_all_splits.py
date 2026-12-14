
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

print("\n===== COMPLETE FLOODNET DATASET AUDIT =====")

print("Dataset folders:",
      [p.name for p in DATASET.iterdir() if p.is_dir()])

for split_name in ["train", "validation", "valadation", "val", "test"]:

    split = DATASET / split_name

    if not split.is_dir():
        continue

    image_dir = split / "input_images"
    mask_dir = split / "ground_truth"

    print("\n" + "=" * 60)
    print("SPLIT:", split_name)

    if not image_dir.is_dir() or not mask_dir.is_dir():
        print("ERROR: input_images or ground_truth folder missing")
        continue

    images = {
        p.stem: p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }

    masks = {
        p.stem.removesuffix("_lab"): p
        for p in mask_dir.glob("*_lab.png")
    }

    image_ids = set(images)
    mask_ids = set(masks)

    matched = sorted(image_ids & mask_ids)
    missing_masks = sorted(image_ids - mask_ids)
    missing_images = sorted(mask_ids - image_ids)

    unreadable = []
    dimension_errors = []

    for image_id in matched:

        image = cv2.imread(str(images[image_id]))
        mask = cv2.imread(
            str(masks[image_id]),
            cv2.IMREAD_UNCHANGED
        )

        if image is None or mask is None:
            unreadable.append(image_id)

        elif image.shape[:2] != mask.shape[:2]:
            dimension_errors.append(image_id)

    print("Original images:", len(images))
    print("Ground-truth masks:", len(masks))
    print("Matched pairs:", len(matched))
    print("Missing masks:", missing_masks[:10])
    print("Missing images:", missing_images[:10])
    print("Unreadable pairs:", len(unreadable))
    print("Dimension mismatches:", len(dimension_errors))

print("\n===== AUDIT FINISHED =====")
