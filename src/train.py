from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def default_device() -> str:
    """为当前机器选择最佳可用训练设备。"""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def validate_data_yaml(data_path: Path) -> None:
    """校验 YOLO 数据集 YAML 是否包含训练所需字段。"""
    if not data_path.exists():
        raise FileNotFoundError(f"未找到数据集 YAML 文件：{data_path}")

    with data_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError(f"数据集 YAML 格式无效：{data_path}")

    required_keys = ("path", "train", "val", "names")
    missing_keys = [key for key in required_keys if key not in data]
    if missing_keys:
        raise ValueError(f"{data_path} 缺少字段：{', '.join(missing_keys)}")

    names = data["names"]
    if not isinstance(names, (dict, list)) or len(names) == 0:
        raise ValueError("数据集 YAML 必须在 'names' 中至少定义一个类别。")


def parse_args() -> argparse.Namespace:
    """从命令行解析训练参数。"""
    parser = argparse.ArgumentParser(description="训练用于畜牧动物检测的 YOLOv8 模型。")
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "livestock" / "data.yaml",
        help="YOLO 数据集 YAML 文件路径。",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="基础 YOLOv8 模型，例如 yolov8n.pt 或 yolov8s.pt。",
    )
    parser.add_argument("--epochs", type=int, default=5, help="训练轮数。")
    parser.add_argument("--imgsz", type=int, default=640, help="训练图片尺寸。")
    parser.add_argument("--batch", type=int, default=8, help="批大小。")
    parser.add_argument(
        "--device",
        type=str,
        default=default_device(),
        help="训练设备：mps、cuda 或 cpu。",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=PROJECT_ROOT / "runs" / "detect",
        help="训练输出目录。",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="yolov8n_livestock",
        help="项目目录下的实验名称。",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="数据加载器工作进程数量。",
    )
    return parser.parse_args()


def main() -> None:
    """校验配置、加载基础模型并启动 YOLOv8 训练。"""
    args = parse_args()
    data_path = args.data.resolve()
    validate_data_yaml(data_path)

    print("训练配置：")
    print(f"  data: {data_path}")
    print(f"  model: {args.model}")
    print(f"  epochs: {args.epochs}")
    print(f"  imgsz: {args.imgsz}")
    print(f"  batch: {args.batch}")
    print(f"  device: {args.device}")
    print(f"  project: {args.project}")
    print(f"  name: {args.name}")

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(args.project),
        name=args.name,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
