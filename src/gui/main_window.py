from __future__ import annotations

import sys
from pathlib import Path

import cv2
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from detector import DetectionResult, YOLODetector, default_device


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "weights" / "yolov8n_livestock.pt"
IMAGE_EXTENSIONS = "图片文件 (*.jpg *.jpeg *.png *.bmp *.webp)"
VIDEO_EXTENSIONS = "视频文件 (*.mp4 *.avi *.mov *.mkv *.m4v)"


class MainWindow(QMainWindow):
    """畜牧动物目标检测系统的 PyQt 主窗口。"""

    def __init__(self) -> None:
        """初始化窗口状态、控件和信号连接。"""
        super().__init__()
        self.setWindowTitle("畜牧场动物目标检测系统")
        self.resize(1200, 760)

        self.detector: YOLODetector | None = None
        self.current_image_path: Path | None = None
        self.current_video_path: Path | None = None
        self.current_model_path = DEFAULT_MODEL_PATH
        self.video_capture: cv2.VideoCapture | None = None
        self.video_timer = QTimer(self)
        self.active_stream_type: str | None = None

        self._build_ui()
        self._connect_signals()
        self._set_initial_state()

    def _build_ui(self) -> None:
        """创建页面布局和所有可见控件。"""
        central_widget = QWidget(self)
        root_layout = QVBoxLayout(central_widget)

        root_layout.addWidget(self._build_top_panel())

        content_layout = QHBoxLayout()
        content_layout.addWidget(self._build_action_panel(), stretch=1)
        content_layout.addWidget(self._build_image_panel(), stretch=4)
        content_layout.addWidget(self._build_result_panel(), stretch=2)
        root_layout.addLayout(content_layout)

        self.setCentralWidget(central_widget)
        self.setStatusBar(QStatusBar(self))

    def _build_top_panel(self) -> QGroupBox:
        """创建模型和推理参数控件。"""
        group = QGroupBox("模型与参数")
        layout = QGridLayout(group)

        self.model_path_label = QLabel(str(self.current_model_path))
        self.model_path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.select_model_button = QPushButton("选择模型")
        self.load_model_button = QPushButton("加载模型")

        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(1, 99)
        self.conf_slider.setValue(25)
        self.conf_value_label = QLabel("0.25")

        self.imgsz_spinbox = QSpinBox()
        self.imgsz_spinbox.setRange(320, 1280)
        self.imgsz_spinbox.setSingleStep(32)
        self.imgsz_spinbox.setValue(640)

        self.device_combo = QComboBox()
        self.device_combo.addItems(["mps", "cpu"])
        detected_device = default_device()
        if detected_device in {"mps", "cpu"}:
            self.device_combo.setCurrentText(detected_device)

        layout.addWidget(QLabel("模型权重"), 0, 0)
        layout.addWidget(self.model_path_label, 0, 1)
        layout.addWidget(self.select_model_button, 0, 2)
        layout.addWidget(self.load_model_button, 0, 3)
        layout.addWidget(QLabel("置信度"), 1, 0)
        layout.addWidget(self.conf_slider, 1, 1)
        layout.addWidget(self.conf_value_label, 1, 2)
        layout.addWidget(QLabel("推理尺寸"), 1, 3)
        layout.addWidget(self.imgsz_spinbox, 1, 4)
        layout.addWidget(QLabel("设备"), 1, 5)
        layout.addWidget(self.device_combo, 1, 6)
        return group

    def _build_action_panel(self) -> QGroupBox:
        """创建图片和视频检测的操作按钮。"""
        group = QGroupBox("操作")
        layout = QVBoxLayout(group)

        self.open_image_button = QPushButton("打开图片")
        self.detect_image_button = QPushButton("图片检测")
        self.open_video_button = QPushButton("打开视频")
        self.start_video_button = QPushButton("开始视频检测")
        self.stop_video_button = QPushButton("停止检测")
        self.start_camera_button = QPushButton("打开摄像头")
        self.clear_button = QPushButton("清空结果")

        layout.addWidget(self.open_image_button)
        layout.addWidget(self.detect_image_button)
        layout.addWidget(self.open_video_button)
        layout.addWidget(self.start_video_button)
        layout.addWidget(self.stop_video_button)
        layout.addWidget(self.start_camera_button)
        layout.addWidget(self.clear_button)
        layout.addStretch()
        return group

    def _build_image_panel(self) -> QGroupBox:
        """创建用于显示原图和检测图的画面区域。"""
        group = QGroupBox("检测画面")
        layout = QVBoxLayout(group)

        self.image_label = QLabel("请选择图片并加载模型")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(640, 480)
        self.image_label.setStyleSheet("QLabel { border: 1px solid #999; background: #f7f7f7; }")

        layout.addWidget(self.image_label)
        return group

    def _build_result_panel(self) -> QGroupBox:
        """创建检测摘要标签和结果表格。"""
        group = QGroupBox("检测结果")
        layout = QVBoxLayout(group)

        self.summary_label = QLabel("目标数量：0 | 耗时：0.00 ms | FPS：0.00")
        self.result_table = QTableWidget(0, 4)
        self.result_table.setHorizontalHeaderLabels(["类别", "置信度", "坐标框", "类别ID"])
        self.result_table.horizontalHeader().setStretchLastSection(True)

        layout.addWidget(self.summary_label)
        layout.addWidget(self.result_table)
        return group

    def _connect_signals(self) -> None:
        """将按钮点击和参数变化连接到界面处理函数。"""
        self.select_model_button.clicked.connect(self.select_model)
        self.load_model_button.clicked.connect(self.load_model)
        self.open_image_button.clicked.connect(self.open_image)
        self.detect_image_button.clicked.connect(self.detect_image)
        self.open_video_button.clicked.connect(self.open_video)
        self.start_video_button.clicked.connect(self.start_video_detection)
        self.stop_video_button.clicked.connect(self.stop_video_detection)
        self.start_camera_button.clicked.connect(self.start_camera_detection)
        self.clear_button.clicked.connect(self.clear_results)
        self.conf_slider.valueChanged.connect(self.update_conf_label)
        self.video_timer.timeout.connect(self.process_next_video_frame)

    def _set_initial_state(self) -> None:
        """设置初始按钮状态和状态栏文本。"""
        self.detect_image_button.setEnabled(False)
        self.start_video_button.setEnabled(False)
        self.stop_video_button.setEnabled(False)
        self.start_camera_button.setEnabled(False)
        self.statusBar().showMessage("请先加载模型")

    def select_model(self) -> None:
        """让用户选择 YOLO .pt 权重文件。"""
        model_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型权重",
            str(PROJECT_ROOT / "weights"),
            "YOLO 权重文件 (*.pt)",
        )
        if not model_path:
            return

        self.current_model_path = Path(model_path)
        self.model_path_label.setText(str(self.current_model_path))
        self.detector = None
        self.detect_image_button.setEnabled(False)
        self.start_video_button.setEnabled(False)
        self.start_camera_button.setEnabled(False)
        self.statusBar().showMessage("模型路径已选择，请点击加载模型")

    def load_model(self) -> None:
        """加载 YOLO 权重，并将检测器保存在内存中。"""
        if not self.current_model_path.exists():
            QMessageBox.warning(self, "模型不存在", f"未找到模型文件：\n{self.current_model_path}")
            return

        try:
            self.detector = YOLODetector(self.current_model_path, device=self.device_combo.currentText())
        except Exception as exc:
            QMessageBox.critical(self, "模型加载失败", str(exc))
            return

        self.detect_image_button.setEnabled(self.current_image_path is not None)
        self.start_video_button.setEnabled(self.current_video_path is not None)
        self.start_camera_button.setEnabled(True)
        self.statusBar().showMessage(f"模型加载成功：{self.current_model_path.name}")

    def open_image(self) -> None:
        """打开图片文件，并在检测前显示。"""
        image_path, _ = QFileDialog.getOpenFileName(
            self,
            "打开图片",
            str(PROJECT_ROOT / "datasets"),
            IMAGE_EXTENSIONS,
        )
        if not image_path:
            return

        self.current_image_path = Path(image_path)
        image = cv2.imread(str(self.current_image_path))
        if image is None:
            QMessageBox.warning(self, "图片读取失败", f"无法读取图片：\n{self.current_image_path}")
            return

        self.show_image(image)
        self.clear_results()
        self.detect_image_button.setEnabled(self.detector is not None)
        self.statusBar().showMessage(f"已打开图片：{self.current_image_path.name}")

    def detect_image(self) -> None:
        """对当前选择的图片运行 YOLO 检测。"""
        if self.detector is None:
            QMessageBox.information(self, "未加载模型", "请先加载模型权重。")
            return
        if self.current_image_path is None:
            QMessageBox.information(self, "未选择图片", "请先打开一张图片。")
            return

        try:
            result = self.detector.predict_image(
                self.current_image_path,
                conf=self.conf_slider.value() / 100.0,
                imgsz=self.imgsz_spinbox.value(),
            )
        except Exception as exc:
            QMessageBox.critical(self, "检测失败", str(exc))
            return

        self.show_detection_result(result)
        self.statusBar().showMessage("图片检测完成")

    def open_video(self) -> None:
        """打开本地视频文件，并预览首帧。"""
        video_path, _ = QFileDialog.getOpenFileName(
            self,
            "打开视频",
            str(PROJECT_ROOT / "datasets"),
            VIDEO_EXTENSIONS,
        )
        if not video_path:
            return

        self.stop_video_detection()
        self.current_video_path = Path(video_path)
        capture = cv2.VideoCapture(str(self.current_video_path))
        if not capture.isOpened():
            QMessageBox.warning(self, "视频打开失败", f"无法打开视频：\n{self.current_video_path}")
            return

        # 先读取一帧用于预览，然后释放资源；用户点击开始按钮时会从头重新打开视频。
        success, frame = capture.read()
        capture.release()
        if not success:
            QMessageBox.warning(self, "视频读取失败", f"无法读取视频首帧：\n{self.current_video_path}")
            return

        self.show_image(frame)
        self.clear_results()
        self.start_video_button.setEnabled(self.detector is not None)
        self.statusBar().showMessage(f"已打开视频：{self.current_video_path.name}")

    def start_video_detection(self) -> None:
        """对已选择的视频启动逐帧 YOLO 检测。"""
        if self.detector is None:
            QMessageBox.information(self, "未加载模型", "请先加载模型权重。")
            return
        if self.current_video_path is None:
            QMessageBox.information(self, "未选择视频", "请先打开一个视频文件。")
            return

        self.stop_video_detection()
        self._start_stream(str(self.current_video_path), "video")

    def start_camera_detection(self) -> None:
        """从默认摄像头启动实时检测。"""
        if self.detector is None:
            QMessageBox.information(self, "未加载模型", "请先加载模型权重。")
            return

        self._start_stream(0, "camera")

    def _start_stream(self, source, stream_type: str) -> None:
        """打开视频类来源，并启动由定时器驱动的逐帧检测。"""
        self.stop_video_detection()
        self.video_capture = cv2.VideoCapture(source)
        if not self.video_capture.isOpened():
            self.video_capture = None
            title = "摄像头打开失败" if stream_type == "camera" else "视频打开失败"
            detail = "无法打开默认摄像头。" if stream_type == "camera" else f"无法打开视频：\n{source}"
            QMessageBox.warning(self, title, detail)
            return

        self.active_stream_type = stream_type
        self.start_video_button.setEnabled(False)
        self.start_camera_button.setEnabled(False)
        self.stop_video_button.setEnabled(True)
        self.detect_image_button.setEnabled(False)
        self.statusBar().showMessage("摄像头检测中" if stream_type == "camera" else "视频检测中")

        # 较短的定时间隔用于保持界面响应；实际速度由每帧模型推理耗时决定。
        self.video_timer.start(1)

    def stop_video_detection(self) -> None:
        """停止视频检测并释放 OpenCV 捕获对象。"""
        if self.video_timer.isActive():
            self.video_timer.stop()

        if self.video_capture is not None:
            self.video_capture.release()
            self.video_capture = None

        self.active_stream_type = None
        self.stop_video_button.setEnabled(False)
        self.start_video_button.setEnabled(self.detector is not None and self.current_video_path is not None)
        self.start_camera_button.setEnabled(self.detector is not None)
        self.detect_image_button.setEnabled(self.detector is not None and self.current_image_path is not None)

    def process_next_video_frame(self) -> None:
        """从当前视频流中读取、检测并显示下一帧。"""
        if self.video_capture is None or self.detector is None:
            self.stop_video_detection()
            return

        success, frame = self.video_capture.read()
        if not success:
            completed_message = "摄像头检测已停止" if self.active_stream_type == "camera" else "视频检测完成"
            self.stop_video_detection()
            self.statusBar().showMessage(completed_message)
            return

        try:
            result = self.detector.predict_frame(
                frame,
                conf=self.conf_slider.value() / 100.0,
                imgsz=self.imgsz_spinbox.value(),
            )
        except Exception as exc:
            self.stop_video_detection()
            QMessageBox.critical(self, "视频检测失败", str(exc))
            return

        self.show_detection_result(result)

    def show_detection_result(self, result: DetectionResult) -> None:
        """渲染检测后的图片，并填充结果表格。"""
        self.show_image(result.image)
        self.summary_label.setText(
            f"目标数量：{len(result.detections)} | "
            f"耗时：{result.elapsed_ms:.2f} ms | FPS：{result.fps:.2f}"
        )

        self.result_table.setRowCount(len(result.detections))
        for row, item in enumerate(result.detections):
            x1, y1, x2, y2 = item.xyxy
            values = [
                item.class_name,
                f"{item.confidence:.3f}",
                f"({x1}, {y1}, {x2}, {y2})",
                str(item.class_id),
            ]
            for column, value in enumerate(values):
                self.result_table.setItem(row, column, QTableWidgetItem(value))

    def show_image(self, image_bgr) -> None:
        """将 OpenCV BGR 图片转换为按比例缩放的 Qt 位图。"""
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        height, width, channels = image_rgb.shape
        bytes_per_line = channels * width
        q_image = QImage(image_rgb.data, width, height, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image).scaled(
            self.image_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.image_label.setPixmap(pixmap)

    def clear_results(self) -> None:
        """清空结果摘要和表格，同时保留已选择的图片和模型。"""
        self.summary_label.setText("目标数量：0 | 耗时：0.00 ms | FPS：0.00")
        self.result_table.setRowCount(0)

    def update_conf_label(self, value: int) -> None:
        """让数字置信度标签与滑块保持同步。"""
        self.conf_value_label.setText(f"{value / 100.0:.2f}")

    def closeEvent(self, event) -> None:
        """窗口关闭前释放视频资源。"""
        self.stop_video_detection()
        event.accept()


def main() -> None:
    """启动 PyQt 应用。"""
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
