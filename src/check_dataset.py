from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import yaml


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FLOAT_TOLERANCE = 1e-6
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_dataset_config(config_path: Path) -> dict:
    """加载并校验 YOLO 数据集 YAML 文件的基本结构。"""
    if not config_path.exists():
        raise FileNotFoundError(f"未找到数据集配置文件：{config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"数据集配置格式无效：{config_path}")

    for key in ("path", "train", "val", "names"):
        if key not in config:
            raise ValueError(f"{config_path} 缺少必需字段 '{key}'")

    return config


def resolve_dataset_root(config_path: Path, config: dict) -> Path:
    """根据 YAML 所在位置或当前项目根目录解析数据集根目录。"""
    dataset_root = Path(config["path"])
    if not dataset_root.is_absolute():
        dataset_root = (config_path.parent / dataset_root).resolve()
        if not dataset_root.exists():
            dataset_root = (Path.cwd() / config["path"]).resolve()
    return dataset_root


def normalize_names(names: object) -> dict[int, str]:
    """将 YOLO 类别名称统一为以整数类别 ID 为索引的字典。"""
    if isinstance(names, list):
        return {index: name for index, name in enumerate(names)}
    if isinstance(names, dict):
        return {int(index): str(name) for index, name in names.items()}
    raise ValueError("'names' 必须是列表或字典")


def label_dir_from_image_dir(image_dir: Path) -> Path:
    """将 images 划分目录转换为对应的 labels 划分目录。"""
    parts = list(image_dir.parts)
    try:
        image_index = len(parts) - 1 - parts[::-1].index("images")
    except ValueError as exc:
        raise ValueError(f"图片目录路径中必须包含 'images' 片段：{image_dir}") from exc

    parts[image_index] = "labels"
    return Path(*parts)


def find_images(image_dir: Path) -> list[Path]:
    """递归查找划分目录中支持的图片文件。"""
    if not image_dir.exists():
        return []
    return sorted(
        path
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def label_relative_path_for_image(image: Path, image_dir: Path) -> Path:
    """根据图片相对路径生成标签相对路径，保留 Roboflow 文件名中的多段后缀。"""
    return image.relative_to(image_dir).with_suffix(".txt")


def comparable_stem(path: Path) -> Path:
    """生成用于图片和标签配对比较的相对路径主干。"""
    return path.with_suffix("")


def parse_label_file(label_path: Path, class_count: int) -> tuple[Counter, list[str]]:
    """解析一个 YOLO 标签文件，并收集类别计数和校验错误。"""
    counts: Counter = Counter()
    errors: list[str] = []

    if not label_path.exists():
        return counts, [f"缺少标签文件：{label_path}"]

    with label_path.open("r", encoding="utf-8") as file:
        for line_number, raw_line in enumerate(file, start=1):
            line = raw_line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) != 5:
                errors.append(f"{label_path}:{line_number} 应包含 5 个值，实际为 {len(parts)} 个")
                continue

            try:
                class_id = int(parts[0])
                bbox = [float(value) for value in parts[1:]]
            except ValueError:
                errors.append(f"{label_path}:{line_number} 包含非数值内容")
                continue

            if class_id < 0 or class_id >= class_count:
                errors.append(f"{label_path}:{line_number} 类别 ID 无效：{class_id}")
                continue

            x_center, y_center, width, height = bbox
            if not all(0.0 <= value <= 1.0 for value in bbox):
                errors.append(f"{label_path}:{line_number} 标注框数值必须位于 [0, 1] 范围内")
                continue

            if width <= 0.0 or height <= 0.0:
                errors.append(f"{label_path}:{line_number} 标注框宽度和高度必须为正数")
                continue

            # YOLO 标注框使用归一化中心点格式；这里只转换为角点坐标用于边界校验。
            x_min = x_center - width / 2
            y_min = y_center - height / 2
            x_max = x_center + width / 2
            y_max = y_center + height / 2
            if (
                x_min < -FLOAT_TOLERANCE
                or y_min < -FLOAT_TOLERANCE
                or x_max > 1.0 + FLOAT_TOLERANCE
                or y_max > 1.0 + FLOAT_TOLERANCE
            ):
                errors.append(f"{label_path}:{line_number} 标注框超出图片边界")
                continue

            counts[class_id] += 1

    return counts, errors


def check_split(dataset_root: Path, split_name: str, image_relative_path: str, class_count: int) -> dict:
    """检查一个数据集划分，并汇总图片与标签的一致性。"""
    image_dir = dataset_root / image_relative_path
    label_dir = label_dir_from_image_dir(image_dir)
    images = find_images(image_dir)
    label_files = sorted(label_dir.rglob("*.txt")) if label_dir.exists() else []

    image_stems = {comparable_stem(image.relative_to(image_dir)) for image in images}
    label_stems = {comparable_stem(label.relative_to(label_dir)) for label in label_files}

    split_counts: Counter = Counter()
    errors: list[str] = []

    if not image_dir.exists():
        errors.append(f"缺少图片目录：{image_dir}")
    if not label_dir.exists():
        errors.append(f"缺少标签目录：{label_dir}")

    for image in images:
        label_path = label_dir / label_relative_path_for_image(image, image_dir)
        counts, label_errors = parse_label_file(label_path, class_count)
        split_counts.update(counts)
        errors.extend(label_errors)

    for extra_label in sorted(label_stems - image_stems):
        errors.append(f"存在无对应图片的标签：{label_dir / extra_label.with_suffix('.txt')}")

    return {
        "split": split_name,
        "image_dir": image_dir,
        "label_dir": label_dir,
        "image_count": len(images),
        "label_count": len(label_files),
        "box_counts": split_counts,
        "errors": errors,
    }


def print_report(results: list[dict], names: dict[int, str]) -> None:
    """打印所有已检查划分的数据集质量报告。"""
    total_counts: Counter = Counter()
    total_errors = 0

    for result in results:
        print(f"\n[{result['split']}]")
        print(f"图片数量：{result['image_count']}")
        print(f"标签数量：{result['label_count']}")
        print(f"图片目录：{result['image_dir']}")
        print(f"标签目录：{result['label_dir']}")

        for class_id, class_name in names.items():
            count = result["box_counts"].get(class_id, 0)
            total_counts[class_id] += count
            print(f"  {class_id} {class_name}: {count}")

        if result["errors"]:
            print("错误：")
            for error in result["errors"][:30]:
                print(f"  - {error}")
            if len(result["errors"]) > 30:
                print(f"  ... 还有 {len(result['errors']) - 30} 个错误")
        else:
            print("错误：0")

        total_errors += len(result["errors"])

    print("\n[标注框总数]")
    for class_id, class_name in names.items():
        print(f"{class_id} {class_name}: {total_counts.get(class_id, 0)}")
    print(f"\n错误总数：{total_errors}")


def parse_args() -> argparse.Namespace:
    """解析数据集检查脚本的命令行参数。"""
    parser = argparse.ArgumentParser(description="检查 YOLO 格式畜牧动物数据集。")
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "livestock" / "data.yaml",
        help="数据集 YAML 文件路径。",
    )
    return parser.parse_args()


def main() -> None:
    """根据配置的 YAML 文件运行数据集校验。"""
    args = parse_args()
    config_path = args.data.resolve()
    config = load_dataset_config(config_path)
    dataset_root = resolve_dataset_root(config_path, config)
    names = normalize_names(config["names"])

    splits = {
        "train": config["train"],
        "val": config["val"],
        "test": config.get("test"),
    }

    results = [
        check_split(dataset_root, split_name, image_relative_path, len(names))
        for split_name, image_relative_path in splits.items()
        if image_relative_path
    ]
    print_report(results, names)


if __name__ == "__main__":
    main()
