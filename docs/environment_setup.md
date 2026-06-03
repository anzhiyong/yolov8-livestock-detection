# 环境配置

## 开发环境

| 项目 | 配置 |
|---|---|
| 操作系统 | macOS arm64 |
| 硬件 | MacBook M4 |
| Python 环境 | Anaconda |
| Conda 环境 | yolov8 |
| Python 版本 | 3.11.15 |
| 深度学习框架 | PyTorch 2.12.0 |
| YOLO 框架 | Ultralytics 8.4.35 |
| 图形界面框架 | PyQt5 5.15.11 |
| 加速设备 | Apple Silicon MPS |

## 环境说明

`yolov8` Conda 环境已配置为忽略用户级 Python 包：

```bash
conda env config vars set -n yolov8 PYTHONNOUSERSITE=1
```

这样可以避免 `~/.local/lib/python3.11/site-packages` 中的包与当前环境发生冲突。

## 验证命令

检查 PyTorch 和 MPS：

```bash
conda run -n yolov8 python -c "import torch; print(torch.__version__); print(torch.backends.mps.is_available())"
```

检查 Ultralytics：

```bash
conda run -n yolov8 python -c "import ultralytics; from ultralytics import YOLO; print(ultralytics.__version__)"
```

检查数据集格式：

```bash
conda run -n yolov8 python src/check_dataset.py --data datasets/livestock/data.yaml
```

运行训练：

```bash
conda run -n yolov8 python src/train.py --model yolov8n.pt --epochs 50 --batch 8 --name yolov8n_livestock
```

运行图片推理：

```bash
conda run -n yolov8 python src/predict_image.py --source datasets/livestock/images/test --model weights/yolov8n_livestock.pt
```

运行视频推理：

```bash
conda run -n yolov8 python src/predict_video.py --source demo.mp4 --model weights/yolov8n_livestock.pt
```

运行图形界面：

```bash
conda run -n yolov8 python src/gui/main_window.py
```

## 复现依赖

Python 依赖包列表记录在：

```text
requirements.txt
```
