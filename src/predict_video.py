from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def default_device() -> str:
    """为当前机器选择最佳可用推理设备。"""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def validate_source(source: Path) -> None:
    """确认视频来源存在，并且是受支持的视频文件。"""
    if not source.exists():
        raise FileNotFoundError(f"未找到视频来源：{source}")

    if not source.is_file():
        raise ValueError(f"视频来源必须是文件：{source}")

    if source.suffix.lower() not in VIDEO_EXTENSIONS:
        supported = ", ".join(sorted(VIDEO_EXTENSIONS))
        raise ValueError(f"不支持的视频扩展名 '{source.suffix}'。支持格式：{supported}")


def validate_model_path(model_path: str) -> None:
    """校验本地权重路径，同时允许使用 YOLO 内置模型名称。"""
    if model_path.endswith(".pt") and "/" in model_path:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"未找到模型权重文件：{path}")


def parse_args() -> argparse.Namespace:
    """从命令行解析视频推理参数。"""
    parser = argparse.ArgumentParser(description="运行 YOLOv8 视频推理。")
    parser.add_argument("--source", type=Path, required=True, help="视频文件路径。")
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
    parser.add_argument("--name", type=str, default="video", help="项目目录下的运行名称。")
    return parser.parse_args()


def main() -> None:
    """加载模型，并对视频文件运行预测。"""
    args = parse_args()
    source = args.source.resolve()
    validate_source(source)
    validate_model_path(args.model)

    print("视频推理配置：")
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
