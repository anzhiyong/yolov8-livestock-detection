from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics import YOLO


@dataclass(frozen=True)
class DetectionItem:
    """YOLO 模型返回的单个检测目标。"""
    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[int, int, int, int]


@dataclass(frozen=True)
class DetectionResult:
    """检测输出，包含渲染后的图片和结构化检测结果。"""
    image: np.ndarray
    detections: list[DetectionItem]
    elapsed_ms: float

    @property
    def fps(self) -> float:
        """将单帧推理耗时换算为每秒帧数。"""
        if self.elapsed_ms <= 0:
            return 0.0
        return 1000.0 / self.elapsed_ms


def default_device() -> str:
    """为图形界面推理选择最佳可用设备。"""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class YOLODetector:
    """对 Ultralytics YOLO 做轻量封装，便于图形界面调用。"""

    def __init__(self, model_path: str | Path, device: str | None = None) -> None:
        """一次性加载模型权重，便于图形界面高效复用检测器。"""
        self.model_path = str(model_path)
        self.device = device or default_device()
        self.model = YOLO(self.model_path)
        self.names = self.model.names

    def predict_frame(self, frame: np.ndarray, conf: float = 0.25, imgsz: int = 640) -> DetectionResult:
        """对 OpenCV 帧运行检测并返回渲染结果。"""
        if frame is None or frame.size == 0:
            raise ValueError("输入帧为空。")

        start = perf_counter()
        results = self.model.predict(
            source=frame,
            conf=conf,
            imgsz=imgsz,
            device=self.device,
            verbose=False,
        )
        elapsed_ms = (perf_counter() - start) * 1000.0

        result = results[0]
        plotted = result.plot()
        detections = self._parse_detections(result)
        return DetectionResult(image=plotted, detections=detections, elapsed_ms=elapsed_ms)

    def predict_image(self, image_path: str | Path, conf: float = 0.25, imgsz: int = 640) -> DetectionResult:
        """从磁盘读取图片，并按单帧方式运行检测。"""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"未找到图片：{path}")

        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"读取图片失败：{path}")

        return self.predict_frame(image, conf=conf, imgsz=imgsz)

    def _parse_detections(self, result) -> list[DetectionItem]:
        """将 Ultralytics 标注框张量转换为普通 Python 数据类对象。"""
        detections: list[DetectionItem] = []
        boxes = result.boxes
        if boxes is None:
            return detections

        for box in boxes:
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            xyxy_values = box.xyxy[0].tolist()
            x1, y1, x2, y2 = (int(round(value)) for value in xyxy_values)
            class_name = str(self.names.get(class_id, class_id))
            detections.append(
                DetectionItem(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    xyxy=(x1, y1, x2, y2),
                )
            )

        return detections
