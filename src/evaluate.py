from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "weights" / "yolov8n_livestock.pt"


def default_device() -> str:
    """为当前机器选择最佳可用评估设备。"""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def validate_data_yaml(data_path: Path) -> None:
    """校验 YOLO 数据集 YAML 是否包含评估所需字段。"""
    if not data_path.exists():
        raise FileNotFoundError(f"未找到数据集 YAML 文件：{data_path}")

    with data_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError(f"数据集 YAML 格式无效：{data_path}")

    for key in ("path", "train", "val", "names"):
        if key not in data:
            raise ValueError(f"数据集 YAML 缺少字段 '{key}'：{data_path}")


def validate_model_path(model_path: Path) -> None:
    """在评估前确认训练后的模型权重文件存在。"""
    if not model_path.exists():
        raise FileNotFoundError(f"未找到模型权重文件：{model_path}")
    if model_path.suffix != ".pt":
        raise ValueError(f"模型权重文件必须是 .pt 文件：{model_path}")


def parse_args() -> argparse.Namespace:
    """从命令行解析评估参数。"""
    parser = argparse.ArgumentParser(description="在畜牧动物数据集上评估 YOLOv8 模型。")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="训练后的 YOLOv8 权重文件路径。",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "livestock" / "data.yaml",
        help="YOLO 数据集 YAML 文件路径。",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=("val", "test"),
        help="需要评估的数据集划分。",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="评估图片尺寸。")
    parser.add_argument("--batch", type=int, default=8, help="批大小。")
    parser.add_argument(
        "--device",
        type=str,
        default=default_device(),
        help="评估设备：mps、cuda 或 cpu。",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=PROJECT_ROOT / "runs" / "evaluate",
        help="评估输出目录。",
    )
    parser.add_argument("--name", type=str, default="val", help="项目目录下的运行名称。")
    return parser.parse_args()


def resolve_model_path(model_path: Path) -> Path:
    """解析评估权重路径；默认权重不存在时自动使用最新训练结果。"""
    if model_path.exists():
        return model_path.resolve()

    if model_path == DEFAULT_MODEL_PATH:
        candidates = sorted(
            (PROJECT_ROOT / "runs" / "detect").glob("*/weights/best.pt"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            latest_model = candidates[0].resolve()
            print(f"默认权重不存在，自动使用最新训练权重：{latest_model}")
            return latest_model

    return model_path.resolve()


def main() -> None:
    """运行 YOLOv8 验证流程，并输出论文中使用的关键指标。"""
    args = parse_args()
    model_path = resolve_model_path(args.model)
    data_path = args.data.resolve()
    validate_model_path(model_path)
    validate_data_yaml(data_path)

    print("评估配置：")
    print(f"  model: {model_path}")
    print(f"  data: {data_path}")
    print(f"  split: {args.split}")
    print(f"  imgsz: {args.imgsz}")
    print(f"  batch: {args.batch}")
    print(f"  device: {args.device}")
    print(f"  project: {args.project}")
    print(f"  name: {args.name}")

    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(data_path),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(args.project),
        name=args.name,
    )

    box_metrics = metrics.box
    print("\n评估指标：")
    print(f"  精确率 precision: {box_metrics.mp:.4f}")
    print(f"  召回率 recall: {box_metrics.mr:.4f}")
    print(f"  mAP50: {box_metrics.map50:.4f}")
    print(f"  mAP50-95: {box_metrics.map:.4f}")


if __name__ == "__main__":
    main()
