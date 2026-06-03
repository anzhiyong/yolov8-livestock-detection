from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path


TARGET_CLASS_ID = 4
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for preparing the chicken COCO dataset."""
    parser = argparse.ArgumentParser(description="Prepare the Kaggle chicken dataset for this project.")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("datasets/raw/kaggle_chicken/dataset/train"),
        help="Path to the extracted chicken dataset directory containing COCO annotations.",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=Path("datasets/livestock"),
        help="Path to the target livestock YOLO dataset.",
    )
    parser.add_argument("--prefix", type=str, default="kaggle_chicken", help="Filename prefix after merging.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train/val/test split.")
    return parser.parse_args()


def load_coco_annotations(annotation_path: Path) -> dict:
    """Load the COCO annotation JSON file."""
    if not annotation_path.exists():
        raise FileNotFoundError(f"COCO annotation file not found: {annotation_path}")
    with annotation_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def split_images(image_ids: list[int], seed: int) -> dict[str, set[int]]:
    """Split image IDs into train/val/test with a 70/20/10 ratio."""
    random.Random(seed).shuffle(image_ids)
    total = len(image_ids)
    train_end = int(total * 0.7)
    val_end = train_end + int(total * 0.2)
    return {
        "train": set(image_ids[:train_end]),
        "val": set(image_ids[train_end:val_end]),
        "test": set(image_ids[val_end:]),
    }


def coco_bbox_to_yolo(bbox: list[float], image_width: int, image_height: int) -> tuple[float, float, float, float] | None:
    """Convert a COCO pixel bbox to normalized YOLO center-format bbox."""
    x, y, width, height = bbox
    if width <= 0 or height <= 0 or image_width <= 0 or image_height <= 0:
        return None

    x_min = max(0.0, x)
    y_min = max(0.0, y)
    x_max = min(float(image_width), x + width)
    y_max = min(float(image_height), y + height)
    clipped_width = x_max - x_min
    clipped_height = y_max - y_min
    if clipped_width <= 0 or clipped_height <= 0:
        return None

    x_center = (x_min + clipped_width / 2) / image_width
    y_center = (y_min + clipped_height / 2) / image_height
    normalized_width = clipped_width / image_width
    normalized_height = clipped_height / image_height
    return x_center, y_center, normalized_width, normalized_height


def prepare_dataset(source_root: Path, target_root: Path, prefix: str, seed: int) -> list[dict]:
    """Convert COCO chicken annotations to YOLO labels and merge them into the target dataset."""
    coco = load_coco_annotations(source_root / "_annotations.coco.json")
    images_by_id = {int(image["id"]): image for image in coco["images"]}
    annotations_by_image_id: dict[int, list[dict]] = defaultdict(list)
    for annotation in coco["annotations"]:
        annotations_by_image_id[int(annotation["image_id"])].append(annotation)

    splits = split_images(list(images_by_id.keys()), seed)
    summaries: list[dict] = []

    for split_name, image_ids in splits.items():
        target_image_dir = target_root / "images" / split_name
        target_label_dir = target_root / "labels" / split_name
        target_image_dir.mkdir(parents=True, exist_ok=True)
        target_label_dir.mkdir(parents=True, exist_ok=True)

        image_count = 0
        label_count = 0
        box_count = 0
        skipped_images = 0

        for image_id in sorted(image_ids):
            image_info = images_by_id[image_id]
            source_image = source_root / image_info["file_name"]
            if not source_image.exists() or source_image.suffix.lower() not in IMAGE_EXTENSIONS:
                skipped_images += 1
                continue

            target_name = f"{prefix}_{source_image.name}"
            target_image = target_image_dir / target_name
            target_label = target_label_dir / Path(target_name).with_suffix(".txt").name

            label_lines: list[str] = []
            for annotation in annotations_by_image_id.get(image_id, []):
                bbox = coco_bbox_to_yolo(annotation["bbox"], image_info["width"], image_info["height"])
                if bbox is None:
                    continue
                bbox_text = [f"{value:.8f}" for value in bbox]
                label_lines.append(" ".join([str(TARGET_CLASS_ID), *bbox_text]))

            shutil.copy2(source_image, target_image)
            target_label.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")

            image_count += 1
            label_count += 1
            box_count += len(label_lines)

        summaries.append(
            {
                "split": split_name,
                "images": image_count,
                "labels": label_count,
                "chicken_boxes": box_count,
                "skipped_images": skipped_images,
            }
        )

    return summaries


def print_summary(summaries: list[dict]) -> None:
    """Print conversion statistics for experiment records."""
    total = Counter()
    for summary in summaries:
        print(f"\n[{summary['split']}]")
        print(f"images: {summary['images']}")
        print(f"labels: {summary['labels']}")
        print(f"chicken_boxes: {summary['chicken_boxes']}")
        print(f"skipped_images: {summary['skipped_images']}")
        total["images"] += summary["images"]
        total["labels"] += summary["labels"]
        total["chicken_boxes"] += summary["chicken_boxes"]
        total["skipped_images"] += summary["skipped_images"]

    print("\n[total]")
    for key, value in total.items():
        print(f"{key}: {value}")


def main() -> None:
    """Prepare and merge the chicken dataset."""
    args = parse_args()
    summaries = prepare_dataset(args.source.resolve(), args.target.resolve(), args.prefix, args.seed)
    print_summary(summaries)


if __name__ == "__main__":
    main()
