# 实验记录

本文件用于记录数据集版本、训练设置、评估指标和实验观察。

## 数据集整理记录

### Kaggle Cattle Dataset

- 日期：2026-05-27
- 来源：Kaggle `amiteshpatra07/cattle-dataset-pig-sheep-cow-horse`
- 原始文件：`datasets/raw/kaggle_cattle/cattle-dataset-pig-sheep-cow-horse.zip`
- 使用版本：`CV-PROJECT-4-C.v3i.yolov8`
- 原始格式：YOLOv8 segmentation
- 目标格式：YOLOv8 object detection
- 处理脚本：`src/prepare_kaggle_cattle.py`

原始类别映射：

| 原始类别 ID | 原始类别名 | 目标类别 ID | 目标类别名 |
|---:|---|---:|---|
| 0 | COW | 0 | cow |
| 1 | horse | 2 | horse |
| 2 | pig | 3 | pig |
| 3 | sheep | 1 | sheep |
| 4 | undefined | - | 删除 |

处理规则：

- 将 segmentation 多边形标注转换为 detection 外接矩形框。
- 将类别编号统一映射到项目数据集定义。
- 删除 `undefined` 类别。
- 对越界标注框进行 `[0, 1]` 范围裁剪。
- 保留原始 train/valid/test 划分，其中 `valid` 映射为 `val`。

整理后数据统计：

| 划分 | 图片数 | 标签数 | cow | sheep | horse | pig | chicken |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 4867 | 4867 | 3259 | 3627 | 388 | 9165 | 0 |
| val | 1195 | 1195 | 663 | 1097 | 110 | 2141 | 0 |
| test | 508 | 508 | 224 | 515 | 47 | 1082 | 0 |
| total | 6570 | 6570 | 4146 | 5239 | 545 | 12388 | 0 |

数据检查结果：

```text
错误总数：0
```

### Kaggle Chicken Detection Dataset

- 日期：2026-05-27
- 来源：Kaggle `hayriyigit/chicken-detection`
- 原始文件：`datasets/raw/kaggle_chicken/chicken-detection.zip`
- 原始格式：COCO JSON
- 目标格式：YOLOv8 object detection
- 处理脚本：`src/prepare_kaggle_chicken.py`
- 目标类别：`chicken`

处理规则：

- 将 COCO 像素坐标标注框转换为 YOLO 归一化中心点格式。
- 将全部 `Chicken` 类别统一映射为项目类别 ID `4`。
- 原始数据集只有 train 目录，因此按固定随机种子 `42` 重新划分为 train/val/test。
- 划分比例约为 70%/20%/10%。

整理后数据统计：

| 划分 | 图片数 | 标签数 | chicken |
|---|---:|---:|---:|
| train | 262 | 262 | 716 |
| val | 75 | 75 | 232 |
| test | 38 | 38 | 95 |
| total | 375 | 375 | 1043 |

### 当前合并数据集统计

| 划分 | 图片数 | 标签数 | cow | sheep | horse | pig | chicken |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 5129 | 5129 | 3259 | 3627 | 388 | 9165 | 716 |
| val | 1270 | 1270 | 663 | 1097 | 110 | 2141 | 232 |
| test | 546 | 546 | 224 | 515 | 47 | 1082 | 95 |
| total | 6945 | 6945 | 4146 | 5239 | 545 | 12388 | 1043 |

最终数据检查结果：

```text
错误总数：0
```

## 训练与评估记录

### YOLOv8n 试训练

- 日期：2026-05-27
- 模型：`yolov8n.pt`
- 训练轮数：5
- 图片尺寸：640
- batch size：8
- 设备：MPS
- 训练输出目录：`runs/detect/yolov8n_livestock2`
- 最佳权重：`runs/detect/yolov8n_livestock2/weights/best.pt`

测试集评估结果：

| 类别 | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| all | 546 | 1962 | 0.881 | 0.869 | 0.901 | 0.718 |
| cow | 139 | 224 | 0.881 | 0.786 | 0.851 | 0.675 |
| sheep | 162 | 514 | 0.771 | 0.753 | 0.787 | 0.585 |
| horse | 45 | 47 | 0.983 | 0.957 | 0.956 | 0.762 |
| pig | 160 | 1082 | 0.950 | 0.905 | 0.971 | 0.766 |
| chicken | 38 | 95 | 0.818 | 0.946 | 0.943 | 0.803 |

汇总指标：

```text
precision: 0.8808
recall: 0.8695
mAP50: 0.9015
mAP50-95: 0.7183
```

测试集图片推理输出：

```text
runs/predict/yolov8n_livestock2_test_images
```
