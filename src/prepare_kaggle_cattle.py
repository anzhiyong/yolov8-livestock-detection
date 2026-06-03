from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path


# Source dataset class IDs:
# 0 COW, 1 horse, 2 pig, 3 sheep, 4 undefined
#
# Target project class IDs:
# 0 cow, 1 sheep, 2 horse, 3 pig, 4 chicken
CLASS_ID_MAP = {
    0: 0,
    1: 2,
    2: 3,
    3: 1,
}

SPLIT_MAP = {
    "train": "train",
    "valid": "val",
    "test": "test",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    """Parse dataset preparation arguments."""
    parser = argparse.ArgumentParser(description="Prepare the Kaggle cattle dataset for this project.")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("datasets/raw/kaggle_cattle/CV-PROJECT-4-C.v3i.yolov8"),
        help="Path to the extracted Kaggle YOLOv8 dataset.",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=Path("datasets/livestock"),
        help="Path to the target livestock YOLO dataset.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="kaggle_cattle",
        help="Filename prefix used to avoid collisions after merging datasets.",
    )
    return parser.parse_args()


def reset_split_dirs(target_root: Path) -> None:
    """Create target split directories and remove only previously generated files from this source."""
    for folder_type in ("images", "labels"):
        for split in ("train", "val", "test"):
            (target_root / folder_type / split).mkdir(parents=True, exist_ok=True)


def remap_label_file(source_label: Path, target_label: Path) -> Counter:
    """Rewrite a YOLO label file with target class IDs and detection boxes.

    The Kaggle source uses YOLO segmentation labels in many files:
    class_id x1 y1 x2 y2 ... xn yn

    This project is an object detection system, so polygon labels are converted
    to normalized bounding boxes:
    class_id x_center y_center width height
    """
    counts: Counter = Counter()
    new_lines: list[str] = []

    for raw_line in source_label.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        parts = line.split()
        source_class_id = int(parts[0])
        if source_class_id not in CLASS_ID_MAP:
            continue

        target_class_id = CLASS_ID_MAP[source_class_id]
        bbox = to_detection_bbox(parts[1:])
        if bbox is None:
            continue

        bbox_text = [f"{value:.8f}" for value in bbox]
        new_lines.append(" ".join([str(target_class_id), *bbox_text]))
        counts[target_class_id] += 1

    target_label.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")
    return counts


def to_detection_bbox(values: list[str]) -> tuple[float, float, float, float] | None:
    """Convert YOLO bbox or polygon coordinates to a normalized bbox."""
    coords = [float(value) for value in values]

    if len(coords) == 4:
        x_center, y_center, width, height = coords
        return clamp_bbox(x_center, y_center, width, height)

    if len(coords) < 6 or len(coords) % 2 != 0:
        return None

    xs = coords[0::2]
    ys = coords[1::2]
    x_min = max(0.0, min(xs))
    y_min = max(0.0, min(ys))
    x_max = min(1.0, max(xs))
    y_max = min(1.0, max(ys))
    width = x_max - x_min
    height = y_max - y_min
    if width <= 0.0 or height <= 0.0:
        return None

    x_center = x_min + width / 2
    y_center = y_min + height / 2
    return clamp_bbox(x_center, y_center, width, height)


def clamp_bbox(x_center: float, y_center: float, width: float, height: float) -> tuple[float, float, float, float] | None:
    """Clip a normalized bbox to the image boundary."""
    x_min = max(0.0, x_center - width / 2)
    y_min = max(0.0, y_center - height / 2)
    x_max = min(1.0, x_center + width / 2)
    y_max = min(1.0, y_center + height / 2)
    clipped_width = x_max - x_min
    clipped_height = y_max - y_min
    if clipped_width <= 0.0 or clipped_height <= 0.0:
        return None

    clipped_x_center = x_min + clipped_width / 2
    clipped_y_center = y_min + clipped_height / 2
    return clipped_x_center, clipped_y_center, clipped_width, clipped_height


def prepare_split(source_root: Path, target_root: Path, source_split: str, target_split: str, prefix: str) -> dict:
    """Copy one split and convert its labels to the project class definition."""
    source_image_dir = source_root / source_split / "images"
    source_label_dir = source_root / source_split / "labels"
    target_image_dir = target_root / "images" / target_split
    target_label_dir = target_root / "labels" / target_split

    if not source_image_dir.exists() or not source_label_dir.exists():
        raise FileNotFoundError(f"Missing source split directories: {source_root / source_split}")

    image_count = 0
    label_count = 0
    box_counts: Counter = Counter()
    skipped_without_label = 0

    for source_image in sorted(source_image_dir.iterdir()):
        if not source_image.is_file() or source_image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        source_label = source_label_dir / source_image.with_suffix(".txt").name
        if not source_label.exists():
            skipped_without_label += 1
            continue

        target_name = f"{prefix}_{source_image.name}"
        target_image = target_image_dir / target_name
        target_label = target_label_dir / Path(target_name).with_suffix(".txt").name

        shutil.copy2(source_image, target_image)
        counts = remap_label_file(source_label, target_label)
        box_counts.update(counts)

        image_count += 1
        label_count += 1

    return {
        "split": target_split,
        "images": image_count,
        "labels": label_count,
        "boxes": box_counts,
        "skipped_without_label": skipped_without_label,
    }


def print_summary(summaries: list[dict]) -> None:
    """Print a concise preparation summary for experiment records."""
    total_boxes: Counter = Counter()
    for summary in summaries:
        print(f"\n[{summary['split']}]")
        print(f"images: {summary['images']}")
        print(f"labels: {summary['labels']}")
        print(f"skipped_without_label: {summary['skipped_without_label']}")
        for class_id in range(5):
            count = summary["boxes"].get(class_id, 0)
            total_boxes[class_id] += count
            print(f"class {class_id}: {count}")

    print("\n[total boxes]")
    for class_id in range(5):
        print(f"class {class_id}: {total_boxes.get(class_id, 0)}")


def main() -> None:
    """Prepare the Kaggle cattle dataset for YOLOv8 training."""
    args = parse_args()
    source_root = args.source.resolve()
    target_root = args.target.resolve()

    if not source_root.exists():
        raise FileNotFoundError(f"Source dataset not found: {source_root}")

    reset_split_dirs(target_root)
    summaries = [
        prepare_split(source_root, target_root, source_split, target_split, args.prefix)
        for source_split, target_split in SPLIT_MAP.items()
    ]
    print_summary(summaries)


if __name__ == "__main__":
    main()
