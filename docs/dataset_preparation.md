# 数据集准备

## 数据集目标

构建一个包含五个类别的 YOLO 格式畜牧动物检测数据集：

| 类别 ID | 英文名称 | 中文名称 |
|---:|---|---|
| 0 | cow | 牛 |
| 1 | sheep | 羊 |
| 2 | horse | 马 |
| 3 | pig | 猪 |
| 4 | chicken | 鸡 |

目标规模：

- 图片总数：2500 至 5000 张
- 每个类别图片数：500 至 1000 张
- 划分比例：训练集 70%，验证集 20%，测试集 10%

## 数据来源优先级

1. Kaggle Cattle Dataset：作为 pig、sheep、cow、horse 的主要来源。
2. Roboflow animals/livestock 数据集：用于补充 chicken 和样本不足的类别。
3. Open Images V7 Animals YOLO：作为备用补充来源。

## 目录结构

下载得到的原始数据集在清洗前应单独存放：

```text
datasets/raw/
```

最终 YOLO 数据集必须使用以下结构：

```text
datasets/livestock/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

每张图片都应有一个同名标签文件：

```text
images/train/cow_0001.jpg
labels/train/cow_0001.txt
```

## YOLO 标签格式

标签文件中每一行表示一个目标：

```text
class_id x_center y_center width height
```

所有坐标都必须归一化到 `[0, 1]` 范围内。

示例：

```text
0 0.5123 0.4381 0.2764 0.3512
```

## 类别映射

将源数据集类别名称映射到最终类别 ID：

| 源类别名称 | 最终类别 | 最终 ID |
|---|---|---:|
| cattle, cow, cows | cow | 0 |
| sheep, lamb | sheep | 1 |
| horse, horses | horse | 2 |
| pig, pigs, swine | pig | 3 |
| chicken, hen, rooster | chicken | 4 |

不属于五个目标类别的样本应删除。

## 数据清洗规则

删除或排除存在以下问题的样本：

- 损坏或无法读取的图片
- 图片与标签缺失配对的样本
- 标签类别不属于五个目标类别的样本
- 标注框超出图片边界的样本
- 无法确认是否为有效负样本的空标签
- 过度重复的图片

## 验证命令

每完成一次数据集整理后运行以下命令：

```bash
conda run -n yolov8 python src/check_dataset.py --data datasets/livestock/data.yaml
```

重要的数据集统计结果和清洗决策记录在：

```text
docs/experiment_records.md
```
