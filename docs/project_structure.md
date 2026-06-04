# 项目结构说明

本文档用于说明本毕业设计项目中各目录和主要 Python 文件的作用，便于后续开发、实验记录、论文撰写和答辩说明。

## 顶层目录

| 路径 | 作用 | 是否建议手动修改 |
|---|---|---|
| `src/` | 核心源码目录，包含数据准备、数据检查、训练、评估、推理和 GUI 程序。 | 是，后续功能改动主要在这里进行。 |
| `src/gui/` | PyQt5 桌面检测系统源码目录。 | 是，界面功能和交互逻辑在这里维护。 |
| `scripts/` | 文档生成脚本目录，用于根据学校模板生成开题报告、任务书和周报。 | 谨慎修改，主要改论文题目、正文内容或个人信息字段。 |
| `docs/` | 项目说明和论文过程文档目录。 | 是，实验记录、环境说明、论文结构说明都放这里。 |
| `datasets/` | 数据集目录，包含原始数据和整理后的 YOLO 数据集。 | 谨慎修改，避免破坏训练集、验证集、测试集划分。 |
| `datasets/raw/` | 下载并解压后的原始数据集。 | 一般不改，且不提交到普通 Git。 |
| `datasets/livestock/` | 最终合并后的畜牧动物 YOLO 数据集。 | 一般不手动改图片和标签，只维护 `data.yaml`。 |
| `runs/` | YOLO 训练、评估、预测自动生成的输出目录。 | 不手动改，主要用于查看实验结果。 |
| `weights/` | 预留的模型权重目录。 | 可放最终模型，但 `.pt` 权重默认不提交普通 Git。 |
| `outputs/` | 生成的 Word 文档输出目录。 | 可查看和提交正式文档。 |
| `.git/` | Git 仓库内部数据。 | 不手动修改。 |
| `.idea/` | PyCharm 项目配置。 | 不提交，不作为论文项目内容。 |

## 配置和说明文件

| 文件 | 作用 |
|---|---|
| `README.md` | 项目总说明，包含项目简介、目录结构和基本运行方式。 |
| `requirements.txt` | Python 依赖说明，用于记录项目运行需要的第三方库。 |
| `.gitignore` | Git 忽略规则，防止数据集、训练输出、模型权重和缓存文件进入普通 Git。 |
| `datasets/livestock/data.yaml` | YOLOv8 数据集配置文件，定义数据集路径、训练/验证/测试划分和类别名称。 |
| `docs/environment_setup.md` | 环境搭建记录，说明 Conda、PyTorch、Ultralytics、MPS 等配置情况。 |
| `docs/dataset_preparation.md` | 数据集准备说明，记录数据来源、格式转换和类别映射。 |
| `docs/experiment_records.md` | 实验记录文档，记录训练参数、评估指标、推理速度和实验观察。 |
| `docs/thesis_structure.md` | 论文结构说明，记录论文章节安排。 |
| `docs/project_structure.md` | 当前文档，说明项目目录和代码文件职责。 |

## 核心 Python 文件

### 数据准备与检查

| 文件 | 主要作用 | 常用场景 |
|---|---|---|
| `src/prepare_kaggle_cattle.py` | 将 Kaggle cattle 数据集整理为本项目统一的 YOLO detection 格式。它会完成类别 ID 映射、segmentation 多边形转检测框、图片和标签复制。 | 第一次构建牛、羊、马、猪数据集，或需要重新生成这些类别数据时运行。 |
| `src/prepare_kaggle_chicken.py` | 将 chicken COCO 数据集转换为 YOLO detection 格式，并按固定随机种子划分 train/val/test。 | 第一次构建鸡类别数据，或需要重新生成 chicken 数据时运行。 |
| `src/check_dataset.py` | 检查最终 YOLO 数据集是否可训练，包括图片数量、标签数量、类别统计、标签格式、边界框范围和图片/标签配对关系。 | 每次重新整理数据集后运行，用于确认数据没有错误。 |

### 模型训练、评估和推理

| 文件 | 主要作用 | 常用场景 |
|---|---|---|
| `src/train.py` | YOLOv8 训练入口。负责读取命令行参数、校验 `data.yaml`、自动选择 `mps/cuda/cpu` 设备并启动训练。 | 训练 YOLOv8n、YOLOv8s 等模型。 |
| `src/evaluate.py` | 模型评估入口。负责加载训练好的 `.pt` 权重，在 val 或 test 集上计算 Precision、Recall、mAP50、mAP50-95。 | 训练完成后评估模型性能，论文第四章实验指标主要来自这里。 |
| `src/predict_image.py` | 图片推理入口。支持对单张图片或图片文件夹运行检测，并保存带检测框的结果图。 | 生成论文中的检测效果图，或测试单张图片效果。 |
| `src/predict_video.py` | 视频推理入口。支持对本地视频文件运行检测，并保存检测后的视频结果。 | 测试系统对视频输入的检测能力。 |

### GUI 桌面系统

| 文件 | 主要作用 | 常用场景 |
|---|---|---|
| `src/gui/detector.py` | GUI 使用的模型推理封装层。它定义 `YOLODetector`，负责加载 YOLO 权重、对图片帧运行检测、解析检测框、统计耗时和 FPS。 | 不直接运行，供 `main_window.py` 调用。 |
| `src/gui/main_window.py` | PyQt5 桌面系统主入口。负责窗口布局、模型选择、模型加载、图片检测、视频检测、摄像头检测、结果表格显示等交互逻辑。 | 运行桌面 GUI 系统时使用。 |
| `src/gui/.gitkeep` | 空目录占位文件，保证 Git 能保留 `src/gui/` 目录。 | 不需要修改。 |

### Word 文档生成

| 文件 | 主要作用 | 常用场景 |
|---|---|---|
| `scripts/create_opening_report.py` | 根据学校开题报告模板生成开题报告 Word 文档。 | 需要重新生成开题报告时运行。 |
| `scripts/create_task_and_weekly_docs.py` | 根据学校任务书和周报模板生成对应 Word 文档。 | 需要重新生成任务书、周报时运行。 |

## 常用运行命令

以下命令均建议在 PyCharm 中使用 Conda 环境 `/opt/homebrew/anaconda3/envs/yolov8/bin/python` 运行。

### 检查数据集

```bash
python src/check_dataset.py
```

### 训练 YOLOv8n

```bash
python src/train.py --model yolov8n.pt --epochs 50 --batch 8 --name yolov8n_livestock_50
```

### 训练 YOLOv8s 对比模型

```bash
python src/train.py --model yolov8s.pt --epochs 50 --batch 8 --name yolov8s_livestock_50
```

### 在测试集上评估模型

```bash
python src/evaluate.py --split test --name yolov8n_livestock_50_test
```

如果需要指定某个权重文件：

```bash
python src/evaluate.py --model "runs/detect/yolov8n_livestock_50/weights/best.pt" --split test --name yolov8n_livestock_50_test
```

### 图片推理

```bash
python src/predict_image.py --source "datasets/livestock/images/test" --model "runs/detect/yolov8n_livestock_50/weights/best.pt" --name yolov8n_test_images
```

### 视频推理

```bash
python src/predict_video.py --source "你的测试视频路径.mp4" --model "runs/detect/yolov8n_livestock_50/weights/best.pt" --name yolov8n_test_video
```

### 启动 GUI

```bash
python src/gui/main_window.py
```

GUI 启动后需要先选择并加载模型权重，推荐使用：

```text
runs/detect/yolov8n_livestock_50/weights/best.pt
```

## 训练输出目录说明

| 路径 | 作用 |
|---|---|
| `runs/detect/<实验名>/weights/best.pt` | 当前实验中验证集指标最好的模型权重。论文和系统演示优先使用它。 |
| `runs/detect/<实验名>/weights/last.pt` | 最后一轮训练保存的模型权重。 |
| `runs/detect/<实验名>/results.csv` | 每一轮训练和验证指标表。 |
| `runs/detect/<实验名>/results.png` | 训练损失和指标变化曲线图。 |
| `runs/detect/<实验名>/confusion_matrix.png` | 混淆矩阵图，可用于论文实验分析。 |
| `runs/evaluate/<评估名>/` | 评估输出目录，保存评估曲线和结果图。 |
| `runs/predict/<预测名>/` | 推理输出目录，保存图片或视频检测结果。 |

## Git 管理规则

普通 Git 主要管理以下内容：

- 源码：`src/`、`scripts/`
- 项目说明：`README.md`、`docs/`
- 配置：`requirements.txt`、`.gitignore`、`datasets/livestock/data.yaml`
- 正式文档：`outputs/` 中的 `.docx`

以下内容默认不进入普通 Git：

- 原始数据集：`datasets/raw/`
- 图片和标签数据：`datasets/livestock/images/`、`datasets/livestock/labels/`
- 训练、评估、推理输出：`runs/`
- 模型权重：`*.pt`
- PyCharm 配置和系统缓存：`.idea/`、`.DS_Store`、`__pycache__/`

这样做的原因是数据集、训练结果和模型权重体积较大，不适合直接放入普通 Git 仓库。如果后续必须把模型权重或数据集也上传到 GitHub，应使用 Git LFS，而不是普通 Git。
