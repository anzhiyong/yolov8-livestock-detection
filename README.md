# YOLOv8 畜牧场动物目标检测毕业设计项目

本项目是一个基于 YOLOv8 的畜牧场动物目标检测系统毕业设计。系统面向五类常见畜牧动物，支持通过命令行脚本和 PyQt5 桌面图形界面进行图片、视频和摄像头实时检测。

论文暂定题目：

```text
基于 YOLOv8 的畜牧场动物目标检测系统设计与实现
```

## 检测类别

| 类别 ID | 英文名称 | 中文名称 |
|---:|---|---|
| 0 | cow | 牛 |
| 1 | sheep | 羊 |
| 2 | horse | 马 |
| 3 | pig | 猪 |
| 4 | chicken | 鸡 |

## 项目结构

```text
Graduation Thesis/
├── datasets/
│   └── livestock/
│       ├── images/
│       │   ├── train/
│       │   ├── val/
│       │   └── test/
│       ├── labels/
│       │   ├── train/
│       │   ├── val/
│       │   └── test/
│       └── data.yaml
├── docs/
│   ├── dataset_preparation.md
│   ├── environment_setup.md
│   ├── experiment_records.md
│   └── thesis_structure.md
├── src/
│   ├── check_dataset.py
│   ├── evaluate.py
│   ├── predict_image.py
│   ├── predict_video.py
│   ├── train.py
│   └── gui/
│       ├── detector.py
│       └── main_window.py
├── weights/
├── runs/
├── requirements.txt
└── README.md
```

## 运行环境

当前开发环境如下：

- macOS arm64
- MacBook M4
- Anaconda 环境：`yolov8`
- Python 3.11.15
- PyTorch 2.12.0
- Ultralytics 8.4.35
- PyQt5 5.15.11
- Apple Silicon MPS 加速

详细的环境验证与复现命令见 [docs/environment_setup.md](docs/environment_setup.md)。

## 数据集准备

最终数据集需采用 YOLO 格式：

```text
datasets/livestock/
├── images/train
├── images/val
├── images/test
├── labels/train
├── labels/val
└── labels/test
```

计划采用多个公开数据集组合构建：

1. Kaggle Cattle Dataset 作为 `pig`、`sheep`、`cow`、`horse` 的主要来源。
2. Roboflow animals/livestock 数据集用于补充 `chicken` 和样本不足的类别。
3. Open Images V7 Animals YOLO 作为备用补充来源。

检查数据集格式：

```bash
conda run -n yolov8 python src/check_dataset.py --data datasets/livestock/data.yaml
```

完整的数据清洗与类别映射规则见 [docs/dataset_preparation.md](docs/dataset_preparation.md)。

## 模型训练

训练主模型 YOLOv8n：

```bash
conda run -n yolov8 python src/train.py \
  --model yolov8n.pt \
  --epochs 50 \
  --batch 8 \
  --name yolov8n_livestock
```

训练对比模型 YOLOv8s：

```bash
conda run -n yolov8 python src/train.py \
  --model yolov8s.pt \
  --epochs 50 \
  --batch 8 \
  --name yolov8s_livestock
```

训练完成后，将选定的权重文件复制或重命名为：

```text
weights/yolov8n_livestock.pt
weights/yolov8s_livestock.pt
```

## 模型评估

在验证集或测试集上评估训练后的模型：

```bash
conda run -n yolov8 python src/evaluate.py \
  --model weights/yolov8n_livestock.pt \
  --split test
```

脚本会输出：

- 精确率（Precision）
- 召回率（Recall）
- mAP@0.5
- mAP@0.5:0.95

## 模型推理

运行图片推理：

```bash
conda run -n yolov8 python src/predict_image.py \
  --source datasets/livestock/images/test \
  --model weights/yolov8n_livestock.pt
```

运行视频推理：

```bash
conda run -n yolov8 python src/predict_video.py \
  --source demo.mp4 \
  --model weights/yolov8n_livestock.pt
```

## 桌面图形界面

启动 PyQt5 桌面应用：

```bash
conda run -n yolov8 python src/gui/main_window.py
```

当前界面功能：

- 模型权重选择
- 图片检测
- 视频检测
- 摄像头实时检测
- 置信度阈值设置
- 推理尺寸设置
- 推理设备选择
- 检测结果表格
- 推理耗时与 FPS 显示

## 当前进度

已完成：

- 项目目录结构
- 数据集 YAML 文件
- 数据集检查脚本
- 模型训练脚本
- 图片推理脚本
- 视频推理脚本
- 模型评估脚本
- PyQt5 图形界面初版
- 环境与数据集准备文档

待完成：

- 公开数据集下载与清洗
- 模型训练
- 实验结果分析
- 论文章节撰写
