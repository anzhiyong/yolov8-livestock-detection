from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK_TEMPLATE = Path("/Users/an/Downloads/任务书模版(1).docx")
WEEKLY_TEMPLATE = Path("/Users/an/Downloads/周报模版(1).docx")
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "task_weekly"

CHINESE_TITLE = "基于 YOLOv8 的畜牧场动物目标检测系统设计与实现"
ENGLISH_TITLE = "Design and Implementation of a YOLOv8-Based Livestock Animal Object Detection System"


def set_paragraph_text(paragraph, text: str, font_size: float = 11, bold: bool = False, align=WD_ALIGN_PARAGRAPH.LEFT) -> None:
    """Set paragraph text with Chinese-friendly font configuration."""
    paragraph.text = ""
    paragraph.alignment = align
    paragraph.paragraph_format.space_after = Pt(3)
    paragraph.paragraph_format.line_spacing = 1.15
    run = paragraph.add_run(text)
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(font_size)
    run.bold = bold


def set_cell_text(cell, text: str, font_size: float = 10.5, bold_first_line: bool = False, align=WD_ALIGN_PARAGRAPH.LEFT) -> None:
    """Replace a table cell with formatted multi-line text."""
    cell.text = ""
    for index, line in enumerate(text.split("\n")):
        paragraph = cell.paragraphs[0] if index == 0 else cell.add_paragraph()
        set_paragraph_text(paragraph, line, font_size, bold_first_line and index == 0, align)


def set_table_cell_margins(table, margin: int = 120) -> None:
    """Apply readable inner margins to all table cells."""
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


TASK_MAIN_CONTENT = """主要内容：
本课题以畜牧场常见动物为研究对象，围绕牛、羊、马、猪、鸡五类目标构建基于 YOLOv8 的动物目标检测系统。课题首先完成公开数据集的收集与整理，针对不同来源数据中类别命名、类别编号和标注格式不一致的问题，进行统一映射、格式转换、数据清洗和训练集、验证集、测试集划分，形成符合 YOLOv8 训练要求的数据集。
在模型训练方面，课题选取 YOLOv8n 作为主模型，完成模型训练、验证和测试，并使用 Precision、Recall、mAP@0.5、mAP@0.5:0.95 等指标评价模型性能。根据实验需要，选取 YOLOv8s 作为对比模型，分析不同模型规模在检测精度、推理速度和部署成本方面的差异，为最终系统模型选择提供依据。
在系统实现方面，课题采用 Python、Ultralytics YOLOv8、OpenCV 和 PyQt5 等技术，开发畜牧场动物目标检测桌面系统。系统应支持模型加载、图片检测、视频检测、摄像头实时检测、检测结果可视化、目标类别与置信度展示等功能。通过系统测试和实验分析，验证该系统在畜牧场动物检测场景中的可行性和应用价值。
论文写作拟围绕研究背景、相关技术、系统需求分析、模型训练与实验设计、系统实现与测试、实验结果分析等方面展开，形成结构完整、实验充分、工程实现清晰的本科毕业论文。"""


TASK_REQUIREMENTS = """主要要求：
1. 理论方面：应掌握目标检测基本原理、YOLO 系列算法发展脉络、YOLOv8 模型特点以及 Precision、Recall、mAP 等评价指标含义，能够结合畜牧场动物检测场景进行分析说明。
2. 数据方面：应完成公开数据集的整理、清洗和格式统一，保证图片与标签文件一一对应，类别编号与项目定义一致，数据集划分合理，并记录数据来源、类别数量和处理过程。
3. 实验方面：应完成 YOLOv8n 模型训练与测试，保存训练曲线、混淆矩阵、评估指标和检测效果图。若进行 YOLOv8s 对比实验，应从精度、速度和模型大小等角度进行分析。
4. 系统方面：应采用模块化设计思想编写代码，保持训练、评估、推理和 GUI 模块相互独立；程序应具有良好的可读性、必要注释和异常处理。
5. 论文方面：论文内容应符合学校本科毕业论文格式要求，章节结构完整，图表规范，引用文献格式统一，实验数据真实可靠，不得虚构结果。
6. 态度方面：应按计划推进毕业设计工作，及时记录实验过程和问题处理情况，定期与指导教师沟通，保证论文和系统按时完成。"""


TASK_REFERENCES = """主要参考文献：
[1] Redmon J, Divvala S, Girshick R, et al. You Only Look Once: Unified, Real-Time Object Detection[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2016: 779-788.
[2] Redmon J, Farhadi A. YOLO9000: Better, Faster, Stronger[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2017: 7263-7271.
[3] Bochkovskiy A, Wang C Y, Liao H Y M. YOLOv4: Optimal Speed and Accuracy of Object Detection[EB/OL]. arXiv:2004.10934, 2020.
[4] Jocher G, Chaurasia A, Qiu J. Ultralytics YOLOv8[EB/OL]. https://github.com/ultralytics/ultralytics, 2023.
[5] Lin T Y, Maire M, Belongie S, et al. Microsoft COCO: Common Objects in Context[C]//European Conference on Computer Vision. Cham: Springer, 2014: 740-755.
[6] Everingham M, Van Gool L, Williams C K I, et al. The Pascal Visual Object Classes Challenge: A Retrospective[J]. International Journal of Computer Vision, 2015, 111(1): 98-136.
[7] He K, Zhang X, Ren S, et al. Deep Residual Learning for Image Recognition[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2016: 770-778.
[8] Ren S, He K, Girshick R, et al. Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2017, 39(6): 1137-1149.
[9] Bradski G. The OpenCV Library[J]. Dr. Dobb's Journal of Software Tools, 2000, 25(11): 120-125.
[10] Riverbank Computing. PyQt Reference Guide[EB/OL]. https://www.riverbankcomputing.com/static/Docs/PyQt5/.
[11] Qiao Y, Kong H, Clark C, et al. Intelligent Perception for Cattle Monitoring: A Review for Cattle Identification, Body Condition Score Evaluation, and Weight Estimation[J]. Computers and Electronics in Agriculture, 2021, 185: 106143."""


TASK_SCHEDULE = """进度安排：
第 1 阶段：完成选题论证与任务确认，明确论文题目、研究对象、检测类别和系统功能范围，查阅目标检测和 YOLOv8 相关资料。
第 2 阶段：完成开发环境配置和数据集准备，收集公开数据集并进行类别映射、标注格式转换、数据清洗和数据集划分。
第 3 阶段：完成 YOLOv8n 模型试训练，验证数据集、训练流程和 MPS 加速环境是否正常，记录初步评估结果。
第 4 阶段：完成训练、评估、图片推理、视频推理和 PyQt GUI 等核心代码模块，实现图片、视频和摄像头实时检测功能。
第 5 阶段：开展 YOLOv8n 正式训练和 YOLOv8s 对比实验，整理 Precision、Recall、mAP、推理速度、模型大小等实验结果。
第 6 阶段：完成论文正文撰写、图表整理、系统截图和实验结果分析，修改论文格式并准备答辩 PPT 和系统演示。"""


WEEKLY_RECORD = """第一周：确定毕业设计选题方向，围绕 YOLOv8 目标检测和畜牧场动物识别场景进行可行性分析，初步确定论文题目为“基于 YOLOv8 的畜牧场动物目标检测系统设计与实现”。
第二周：查阅 YOLO 系列算法、目标检测评价指标和农业智能监测相关资料，明确论文整体结构，确定系统以图片、视频、摄像头检测为主要功能。
第三周：完成开发环境检查与修复，配置 Anaconda yolov8 环境，确认 PyTorch、Ultralytics、OpenCV、PyQt5 可用，并验证 Apple Silicon MPS 加速可用。
第四周：收集并整理公开数据集，下载 Kaggle Cattle Dataset 和 Chicken Detection 数据集，完成 cow、sheep、horse、pig、chicken 五类目标的数据来源确认。
第五周：编写数据检查与整理脚本，完成 segmentation 到 detection、COCO 到 YOLO 的格式转换，统一类别编号并清洗无效标注，最终数据集检查错误数为 0。
第六周：编写 YOLOv8 训练、评估、图片推理和视频推理脚本，完成 YOLOv8n 5 轮试训练，并在 test 集上得到 Precision、Recall、mAP50、mAP50-95 等初步指标。
第七周：开发 PyQt5 桌面检测系统，实现模型加载、图片检测、视频检测、摄像头实时检测、目标类别、置信度、检测耗时和 FPS 显示等功能。
第八周：进行系统功能测试和实验结果整理，补充实验记录文档，准备后续 YOLOv8n 正式训练、YOLOv8s 对比实验以及论文正文撰写工作。"""


def build_task_doc() -> Path:
    """Fill the thesis task document template."""
    doc = Document(TASK_TEMPLATE)
    if doc.paragraphs:
        set_paragraph_text(doc.paragraphs[0], "黑龙江外国语学院", 18, True, WD_ALIGN_PARAGRAPH.CENTER)
    if len(doc.paragraphs) > 1:
        set_paragraph_text(doc.paragraphs[1], "本科毕业论文（设计）任务书", 18, True, WD_ALIGN_PARAGRAPH.CENTER)

    table = doc.tables[0]
    set_table_cell_margins(table)

    set_cell_text(table.cell(0, 1), "信息工程学院", align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(table.cell(0, 5), "软件工程一班", align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(table.cell(1, 1), "安志勇", align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(table.cell(1, 5), "2332132", align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(table.cell(2, 1), "邱圣玮", align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(table.cell(2, 5), "", align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(table.cell(3, 1), f"（中文）{CHINESE_TITLE}", align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(table.cell(4, 1), f"（外文）{ENGLISH_TITLE}", 10, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(table.cell(5, 1), "专业理论□  社会实践□  工程实践☑  学科竞赛□   导师课题□\n大创项目□  社会委托服务项目□  行企需要□   其他□", align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(table.cell(6, 1), "是□      否☑", align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(table.cell(7, 0), TASK_MAIN_CONTENT, 10.5, True)
    set_cell_text(table.cell(8, 0), TASK_REQUIREMENTS, 10.5, True)
    set_cell_text(table.cell(9, 0), TASK_REFERENCES, 9.5, True)
    set_cell_text(table.cell(10, 0), TASK_SCHEDULE, 10.5, True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "基于YOLOv8的畜牧场动物目标检测系统设计与实现-任务书.docx"
    doc.save(out)
    return out


def build_weekly_doc() -> Path:
    """Fill the weekly teacher guidance record template."""
    doc = Document(WEEKLY_TEMPLATE)
    if doc.paragraphs:
        set_paragraph_text(doc.paragraphs[0], "黑龙江外国语学院本科毕业论文（设计）教师指导记录表", 16, True, WD_ALIGN_PARAGRAPH.CENTER)

    table = doc.tables[0]
    set_table_cell_margins(table)
    set_cell_text(table.cell(0, 1), "信息工程学院", align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(table.cell(0, 7), "软件工程一班", align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(table.cell(1, 1), "安志勇", align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(table.cell(1, 4), "2332132", align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(table.cell(1, 7), "邱圣玮", align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(table.cell(2, 1), CHINESE_TITLE, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(table.cell(3, 0), WEEKLY_RECORD, 10.5, True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "基于YOLOv8的畜牧场动物目标检测系统设计与实现-周报.docx"
    doc.save(out)
    return out


def main() -> None:
    """Generate both task and weekly report documents."""
    print(build_task_doc())
    print(build_weekly_doc())


if __name__ == "__main__":
    main()
