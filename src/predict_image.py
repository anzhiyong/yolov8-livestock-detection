from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def default_device() -> str:
    """为当前机器选择最佳可用推理设备。"""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def validate_source(source: Path) -> None:
    """确认图片来源存在，并且格式受支持。"""
    if not source.exists():
        raise FileNotFoundError(f"未找到图片来源：{source}")

    if source.is_file() and source.suffix.lower() not in IMAGE_EXTENSIONS:
        supported = ", ".join(sorted(IMAGE_EXTENSIONS))
        raise ValueError(f"不支持的图片扩展名 '{source.suffix}'。支持格式：{supported}")

    if source.is_dir():
        has_images = any(
            path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS for path in source.rglob("*")
        )
        if not has_images:
            raise ValueError(f"目录中未找到受支持的图片：{source}")


def validate_model_path(model_path: str) -> None:
    """校验本地权重路径，同时允许使用 YOLO 内置模型名称。"""
    if model_path.endswith(".pt") and "/" in model_path:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"未找到模型权重文件：{path}")


def parse_args() -> argparse.Namespace:
    """从命令行解析图片推理参数。"""
    parser = argparse.ArgumentParser(description="运行 YOLOv8 图片推理。")
    parser.add_argument("--source", type=Path, required=True, help="图片文件或图片目录路径。")
    parser.add_argument(
        "--model",
        type=str,
        default=str(PROJECT_ROOT / "weights" / "yolov8n_livestock.pt"),
        help="训练后权重文件路径或 YOLO 模型名称。",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值。")
    parser.add_argument("--imgsz", type=int, default=640, help="推理图片尺寸。")
    parser.add_argument(
        "--device",
        type=str,
        default=default_device(),
        help="推理设备：mps、cuda 或 cpu。",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=PROJECT_ROOT / "runs" / "predict",
        help="预测输出目录。",
    )
    parser.add_argument("--name", type=str, default="image", help="项目目录下的运行名称。")
    return parser.parse_args()


def main() -> None:
    """加载模型，并对单张图片或图片目录运行预测。"""
    args = parse_args()
    source = args.source.resolve()
    validate_source(source)
    validate_model_path(args.model)

    print("图片推理配置：")
    print(f"  source: {source}")
    print(f"  model: {args.model}")
    print(f"  conf: {args.conf}")
    print(f"  imgsz: {args.imgsz}")
    print(f"  device: {args.device}")
    print(f"  project: {args.project}")
    print(f"  name: {args.name}")

    model = YOLO(args.model)
    model.predict(
        source=str(source),
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        project=str(args.project),
        name=args.name,
        save=True,
    )


if __name__ == "__main__":
    main()
