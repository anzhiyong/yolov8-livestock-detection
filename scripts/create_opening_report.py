from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = Path("/Users/an/Downloads/开题报告模版.docx")
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "opening_report" / "基于YOLOv8的畜牧场动物目标检测系统设计与实现-开题报告.docx"


def set_cell_text(cell, text: str, font_size: float = 11, bold_first_line: bool = False) -> None:
    """Replace a table cell with multi-paragraph Chinese text and consistent formatting."""
    cell.text = ""
    lines = text.split("\n")
    for index, line in enumerate(lines):
        paragraph = cell.paragraphs[0] if index == 0 else cell.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.space_after = Pt(3)
        paragraph.paragraph_format.line_spacing = 1.15
        run = paragraph.add_run(line)
        run.font.name = "宋体"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        run.font.size = Pt(font_size)
        if bold_first_line and index == 0:
            run.bold = True


def set_center_cell_text(cell, text: str, font_size: float = 11, bold: bool = False) -> None:
    """Set short metadata fields centered in the template table."""
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text)
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(font_size)
    run.bold = bold


def set_paragraph_text(paragraph, text: str, font_size: float, bold: bool = False) -> None:
    """Set a document paragraph while preserving the original paragraph role."""
    paragraph.text = ""
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text)
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(font_size)
    run.bold = bold


def set_table_cell_margins(table, margin: int = 120) -> None:
    """Apply readable internal margins to all table cells."""
    for row in table.rows:
        for cell in row.cells:
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_mar = tc_pr.first_child_found_in("w:tcMar")
            if tc_mar is None:
                tc_mar = OxmlElement("w:tcMar")
                tc_pr.append(tc_mar)
            for side in ("top", "left", "bottom", "right"):
                node = tc_mar.find(qn(f"w:{side}"))
                if node is None:
                    node = OxmlElement(f"w:{side}")
                    tc_mar.append(node)
                node.set(qn("w:w"), str(margin))
                node.set(qn("w:type"), "dxa")


BACKGROUND = """选题的背景和意义：
1. 选题背景
随着计算机视觉和深度学习技术的发展，目标检测算法已经广泛应用于智能交通、工业检测、农业生产和公共安全等领域。畜牧业作为农业生产的重要组成部分，正在向数字化、智能化和精细化管理方向发展。在传统畜牧场管理过程中，动物数量统计、异常状态巡查和场景监控等工作主要依赖人工完成，存在工作强度大、实时性不足、漏检率较高和管理成本较高等问题。尤其在牛、羊、马、猪、鸡等多类别动物共存的畜牧场场景中，动物个体之间容易出现遮挡、尺度变化和背景复杂等情况，给自动检测带来一定难度。
YOLO 系列算法是一类典型的一阶段目标检测算法，具有检测速度快、部署方便和端到端推理效率高等特点。YOLOv8 在模型结构、训练策略和工程化接口方面进一步优化，能够较好地兼顾检测精度与实时性，适合应用于畜牧场动物目标检测系统。本课题拟基于 YOLOv8 构建畜牧场动物目标检测模型，并开发支持图片、视频和摄像头实时检测的 PyQt 桌面系统，为畜牧场智能监测提供可运行的软件原型。
2. 选题意义
2.1 理论意义
本课题围绕 YOLOv8 在畜牧场多类别动物检测任务中的应用展开，能够加深对目标检测基本流程、数据集构建、模型训练、评价指标和推理部署等关键环节的理解。通过对 cow、sheep、horse、pig、chicken 五类目标进行检测实验，可以分析不同类别样本数量、目标尺度、遮挡情况和复杂背景对检测结果的影响，为轻量化目标检测模型在农业场景中的应用提供实验参考。
2.2 现实意义
从实际应用角度看，畜牧场动物检测系统能够辅助完成动物识别、数量统计和场景监控等任务，减少人工巡查压力，提高管理效率。系统支持图片、视频和摄像头三类输入，能够满足离线检测和实时监测的基本需求。将训练后的 YOLOv8 模型集成到桌面 GUI 中，也有助于提高系统的可用性和展示效果，符合软件工程专业毕业设计对工程实现能力和应用价值的要求。"""


CONTENT = """研究的基本内容和拟解决的主要问题：
1. 研究的基本内容
本课题的研究内容主要包括以下几个方面：
（1）畜牧场动物检测数据集构建。基于 Kaggle、Roboflow 等公开数据集，筛选牛、羊、马、猪、鸡五类畜牧场常见动物图像，完成类别映射、格式统一、数据清洗和训练集、验证集、测试集划分。对于不同来源的数据，统一转换为 YOLO 目标检测格式，保证图片与标签一一对应。
（2）YOLOv8 模型训练与评估。选取 YOLOv8n 作为主模型，利用整理后的数据集进行训练，并通过 Precision、Recall、mAP@0.5、mAP@0.5:0.95 等指标评价模型性能。根据实验需要，选取 YOLOv8s 作为对比模型，分析不同模型规模在精度、速度和部署成本方面的差异。
（3）畜牧场动物检测系统设计与实现。基于 Python、Ultralytics YOLOv8、OpenCV 和 PyQt5 设计桌面应用程序，实现模型加载、图片检测、视频检测、摄像头实时检测、检测结果显示、目标类别与置信度展示等功能。
（4）实验结果分析与系统测试。对训练过程、测试集指标、类别检测效果、推理速度和 GUI 运行效果进行分析，总结系统在畜牧场动物检测任务中的有效性，并指出样本不均衡、复杂场景遮挡和小目标检测等方面的不足。
2. 拟解决的主要问题
本课题拟解决的主要问题包括：第一，公开数据集来源不同、类别编号和标注格式不统一，需要完成数据清洗和类别统一；第二，畜牧场动物目标存在姿态差异、尺度变化、遮挡和背景干扰，需要通过 YOLOv8 模型训练提高检测鲁棒性；第三，模型训练结果需要以直观方式展示，因此需要设计可视化桌面系统；第四，论文实验部分需要形成可量化的评价指标和对比分析，支撑系统设计的合理性。
3. 论文基本结构
论文拟分为六章：第 1 章为绪论，介绍研究背景、意义和国内外研究现状；第 2 章为相关理论与技术，介绍目标检测、YOLOv8、OpenCV 和 PyQt 等技术；第 3 章为系统需求分析与总体设计，说明系统功能、架构和检测流程；第 4 章为模型训练与实验设计，介绍数据集构建、训练参数和评价指标；第 5 章为系统实现与测试，说明图片、视频、摄像头检测和 GUI 界面实现；第 6 章为实验结果分析，展示模型评价结果、类别检测效果和系统运行效果，最后给出结论与展望。"""


METHODS = """研究方法及措施：
1. 文献研究法
通过查阅目标检测、YOLO 系列算法、农业智能监测和深度学习模型部署等相关文献，了解目标检测技术的发展脉络和典型应用场景，为论文理论部分和技术路线设计提供依据。
2. 数据集构建与预处理方法
采用公开数据集整理方式构建畜牧场动物检测数据集。针对不同数据源中类别名称、类别编号和标注格式不一致的问题，进行统一映射和格式转换。对无效标签、越界标注框、无关类别和损坏图片进行清洗，并按照训练集、验证集和测试集进行组织。
3. 实验研究法
以 YOLOv8n 为主模型开展训练实验，记录训练轮数、图片尺寸、batch size、硬件环境和评价指标。通过测试集评估模型在五类动物上的检测效果，并根据需要训练 YOLOv8s 作为对比模型，分析模型规模对检测精度和推理速度的影响。
4. 软件工程实现方法
按照模块化设计思想组织项目代码，将数据检查、模型训练、图片推理、视频推理、模型评估和 GUI 界面分别封装为独立模块，提高代码的可读性、可维护性和可复用性。系统界面采用 PyQt5 实现，检测逻辑由独立的 YOLODetector 模块封装，避免界面代码与模型推理代码过度耦合。
5. 系统测试方法
通过图片检测、视频检测和摄像头实时检测三类测试验证系统功能完整性；通过 Precision、Recall、mAP 等指标验证模型性能；通过界面运行截图和检测结果图展示系统实际效果。"""


SCHEDULE = """研究工作的步骤与进度：
第一阶段：选题与需求分析。明确课题方向为基于 YOLOv8 的畜牧场动物目标检测系统，确定检测类别为 cow、sheep、horse、pig、chicken，完成论文题目、研究内容和系统功能边界设计。
第二阶段：环境搭建与数据集准备。配置 Anaconda、Python、PyTorch、Ultralytics、OpenCV 和 PyQt5 环境；收集公开动物检测数据集，完成类别映射、格式转换、数据清洗和 YOLO 数据集组织。
第三阶段：模型训练与初步评估。使用 YOLOv8n 进行试训练，验证数据集和训练流程正确性；记录 Precision、Recall、mAP@0.5 和 mAP@0.5:0.95 等指标，分析初步检测效果。
第四阶段：系统功能实现。完成训练脚本、评估脚本、图片推理、视频推理和 PyQt GUI 模块，实现模型加载、图片检测、视频检测、摄像头实时检测和检测结果展示。
第五阶段：正式实验与结果分析。开展 YOLOv8n 正式训练，必要时进行 YOLOv8s 对比训练，整理训练曲线、混淆矩阵、类别指标表和检测效果图，分析模型优缺点。
第六阶段：论文撰写与答辩准备。按照学校论文格式完成各章节正文、图表、参考文献和致谢，整理系统运行截图和答辩 PPT，准备答辩演示。"""


REFERENCES = """主要参考文献：
[1] Redmon J, Divvala S, Girshick R, et al. You Only Look Once: Unified, Real-Time Object Detection[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2016: 779-788.
[2] Redmon J, Farhadi A. YOLO9000: Better, Faster, Stronger[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2017: 7263-7271.
[3] Bochkovskiy A, Wang C Y, Liao H Y M. YOLOv4: Optimal Speed and Accuracy of Object Detection[EB/OL]. arXiv:2004.10934, 2020.
[4] Jocher G, Chaurasia A, Qiu J. Ultralytics YOLOv8[EB/OL]. https://github.com/ultralytics/ultralytics, 2023.
[5] Lin T Y, Maire M, Belongie S, et al. Microsoft COCO: Common Objects in Context[C]//European Conference on Computer Vision. Cham: Springer, 2014: 740-755.
[6] Everingham M, Van Gool L, Williams C K I, et al. The Pascal Visual Object Classes Challenge: A Retrospective[J]. International Journal of Computer Vision, 2015, 111(1): 98-136.
[7] He K, Zhang X, Ren S, et al. Deep Residual Learning for Image Recognition[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2016: 770-778.
[8] Girshick R. Fast R-CNN[C]//Proceedings of the IEEE International Conference on Computer Vision. 2015: 1440-1448.
[9] Ren S, He K, Girshick R, et al. Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2017, 39(6): 1137-1149.
[10] Bradski G. The OpenCV Library[J]. Dr. Dobb's Journal of Software Tools, 2000, 25(11): 120-125.
[11] Riverbank Computing. PyQt Reference Guide[EB/OL]. https://www.riverbankcomputing.com/static/Docs/PyQt5/.
[12] Qiao Y, Kong H, Clark C, et al. Intelligent Perception for Cattle Monitoring: A Review for Cattle Identification, Body Condition Score Evaluation, and Weight Estimation[J]. Computers and Electronics in Agriculture, 2021, 185: 106143."""


def build_report() -> None:
    """Fill the opening report template with the selected thesis proposal content."""
    doc = Document(TEMPLATE_PATH)

    set_paragraph_text(doc.paragraphs[0], "黑龙江外国语学院", 18, True)
    set_paragraph_text(doc.paragraphs[1], "本科毕业论文（设计）开题报告", 18, True)
    if len(doc.paragraphs) > 2:
        doc.paragraphs[2].text = ""

    table = doc.tables[0]
    set_table_cell_margins(table)

    set_center_cell_text(table.cell(3, 1), "（中文）基于 YOLOv8 的畜牧场动物目标检测系统设计与实现", 11)
    set_center_cell_text(table.cell(4, 1), "（外文）Design and Implementation of a YOLOv8-Based Livestock Animal Object Detection System", 10)

    set_cell_text(table.cell(5, 0), BACKGROUND, 10.5, True)
    set_cell_text(table.cell(6, 0), CONTENT, 10.5, True)
    set_cell_text(table.cell(7, 0), METHODS, 10.5, True)
    set_cell_text(table.cell(8, 0), SCHEDULE, 10.5, True)
    set_cell_text(table.cell(9, 0), REFERENCES, 9.5, True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT_PATH)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    build_report()
