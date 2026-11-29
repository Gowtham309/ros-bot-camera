"""
Dedicated Object Detection & 3D Spatial Perception Page.

Features:
- Large high-resolution RGB Detection Viewport with 3D tags.
- Live Confidence Threshold and IoU Threshold sliders.
- Interactive Target Class Checklist with Quick-Select presets (Office, Rover Obstacles, All).
- Sortable 3D Obstacle Table with explicit axial depth Z vs Euclidean range R separation.
"""

from typing import Optional, List
import numpy as np

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFrame,
    QLabel,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QCheckBox,
    QPushButton,
    QGroupBox,
    QScrollArea,
    QSplitter,
)

from ..styles import (
    COLOR_CARD_BG,
    COLOR_BORDER,
    COLOR_CYAN,
    COLOR_GREEN,
    COLOR_AMBER,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FONT_MONO,
)
from ..widgets.video_display import VideoDisplayWidget
from ...detection.object_detector import Detection, COCO_CLASSES


class DetectionPage(QWidget):
    """Dedicated Object Detection analysis, tuning, and 3D telemetry page."""
    params_changed = Signal(float, float, list)  # (conf_thresh, iou_thresh, target_classes)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # Header Title
        header = QLabel("3D OBJECT DETECTION & SPATIAL PERCEPTION")
        header.setStyleSheet(f"color: {COLOR_CYAN}; font-size: 16px; font-weight: 700;")
        layout.addWidget(header)

        # Main Horizontal Splitter (Left: Video & Table, Right: Control Sliders & Class Checklist)
        splitter = QSplitter(Qt.Horizontal)

        # Left Container
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)

        # Video Viewport
        self.video_display = VideoDisplayWidget()
        left_layout.addWidget(self.video_display, 3)

        # Table Box
        table_box = QFrame()
        table_box.setStyleSheet(f"background-color: {COLOR_CARD_BG}; border: 1px solid {COLOR_BORDER}; border-radius: 8px; padding: 6px;")
        t_layout = QVBoxLayout(table_box)
        t_title = QLabel("DETECTED OBSTACLES (SORTABLE TABLE)")
        t_title.setStyleSheet(f"color: {COLOR_CYAN}; font-size: 11px; font-weight: 700;")
        t_layout.addWidget(t_title)

        self.table = QTableWidget()
        self.table.setColumnCount(6)
        self.table.setHorizontalHeaderLabels(["Class", "Confidence", "Axial Depth Z", "Euclidean Range R", "3D Position [X, Y, Z]", "Reliability"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSortingEnabled(True)
        self.table.verticalHeader().setVisible(False)
        t_layout.addWidget(self.table)
        left_layout.addWidget(table_box, 2)

        splitter.addWidget(left_widget)

        # Right Controls Container (Width 320)
        right_widget = QWidget()
        right_widget.setFixedWidth(320)
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)

        # 1. Thresholds Box
        thresh_box = QGroupBox("DETECTION SENSITIVITY")
        thresh_box.setStyleSheet(f"QGroupBox {{ color: {COLOR_CYAN}; font-weight: 600; border: 1px solid {COLOR_BORDER}; border-radius: 6px; padding-top: 14px; background: {COLOR_CARD_BG}; }}")
        tb_layout = QVBoxLayout(thresh_box)

        # Confidence Slider
        conf_hdr = QHBoxLayout()
        conf_hdr.addWidget(QLabel("Confidence Cutoff:"))
        self.conf_val_lbl = QLabel("0.30")
        self.conf_val_lbl.setStyleSheet(f"color: {COLOR_CYAN}; font-family: {FONT_MONO}; font-weight: 600;")
        conf_hdr.addWidget(self.conf_val_lbl, 0, Qt.AlignRight)
        tb_layout.addLayout(conf_hdr)

        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(10, 90)
        self.conf_slider.setValue(30)
        self.conf_slider.valueChanged.connect(self._on_slider_changed)
        tb_layout.addWidget(self.conf_slider)

        # IoU Slider
        iou_hdr = QHBoxLayout()
        iou_hdr.addWidget(QLabel("NMS IoU Threshold:"))
        self.iou_val_lbl = QLabel("0.45")
        self.iou_val_lbl.setStyleSheet(f"color: {COLOR_CYAN}; font-family: {FONT_MONO}; font-weight: 600;")
        iou_hdr.addWidget(self.iou_val_lbl, 0, Qt.AlignRight)
        tb_layout.addLayout(iou_hdr)

        self.iou_slider = QSlider(Qt.Horizontal)
        self.iou_slider.setRange(10, 90)
        self.iou_slider.setValue(45)
        self.iou_slider.valueChanged.connect(self._on_slider_changed)
        tb_layout.addWidget(self.iou_slider)

        right_layout.addWidget(thresh_box)

        # 2. Target Class Filter Checklist Box
        class_box = QGroupBox("TARGET CLASS FILTERS")
        class_box.setStyleSheet(f"QGroupBox {{ color: {COLOR_CYAN}; font-weight: 600; border: 1px solid {COLOR_BORDER}; border-radius: 6px; padding-top: 14px; background: {COLOR_CARD_BG}; }}")
        cb_layout = QVBoxLayout(class_box)

        # Preset buttons
        preset_layout = QHBoxLayout()
        self.btn_select_all = QPushButton("Select All")
        self.btn_select_all.clicked.connect(self._select_all_classes)
        self.btn_clear_all = QPushButton("Clear All")
        self.btn_clear_all.clicked.connect(self._clear_all_classes)
        preset_layout.addWidget(self.btn_select_all)
        preset_layout.addWidget(self.btn_clear_all)
        cb_layout.addLayout(preset_layout)

        # Scrollable list of checkboxes
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("background: transparent; border: none;")
        scroll_content = QWidget()
        self.checks_layout = QVBoxLayout(scroll_content)
        self.checks_layout.setContentsMargins(4, 4, 4, 4)
        self.checks_layout.setSpacing(4)

        self.class_checkboxes = {}
        for cname in sorted(COCO_CLASSES):
            cb = QCheckBox(cname.replace("_", " ").title())
            cb.setChecked(True)
            cb.stateChanged.connect(self._on_slider_changed)
            self.class_checkboxes[cname] = cb
            self.checks_layout.addWidget(cb)

        scroll.setWidget(scroll_content)
        cb_layout.addWidget(scroll)
        right_layout.addWidget(class_box, 1)

        splitter.addWidget(right_widget)
        layout.addWidget(splitter)

    def _select_all_classes(self):
        for cb in self.class_checkboxes.values():
            cb.setChecked(True)
        self._on_slider_changed()

    def _clear_all_classes(self):
        for cb in self.class_checkboxes.values():
            cb.setChecked(False)
        self._on_slider_changed()

    def _on_slider_changed(self):
        conf = self.conf_slider.value() / 100.0
        iou = self.iou_slider.value() / 100.0
        self.conf_val_lbl.setText(f"{conf:.2f}")
        self.iou_val_lbl.setText(f"{iou:.2f}")

        active_classes = [cname for cname, cb in self.class_checkboxes.items() if cb.isChecked()]
        self.params_changed.emit(conf, iou, active_classes)

    def update_detections(self, annotated_bgr: np.ndarray, detections: List[Detection]):
        """Render annotated RGB frame and update sortable table."""
        self.video_display.set_frame(annotated_bgr)

        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(detections))

        for row, det in enumerate(detections):
            item_class = QTableWidgetItem(det.class_name.upper())
            item_conf = QTableWidgetItem(f"{det.confidence:.2f}")

            # Axial Z vs Euclidean Range R
            dist_str = f"{det.distance_m:.2f} m" if det.is_distance_valid and det.distance_m is not None else "UNRELIABLE"
            range_str = f"{det.range_m:.2f} m" if det.is_distance_valid and det.range_m is not None else "N/A"
            pos_str = f"[{det.point_3d[0]:+.2f}, {det.point_3d[1]:+.2f}, {det.point_3d[2]:.2f}]" if det.is_distance_valid and det.point_3d is not None else "N/A"
            status_str = "VALID 3D" if det.is_distance_valid else f"REJECTED: {det.rejection_reason}"

            item_z = QTableWidgetItem(dist_str)
            item_r = QTableWidgetItem(range_str)
            item_pos = QTableWidgetItem(pos_str)
            item_status = QTableWidgetItem(status_str)

            color = Qt.green if det.is_distance_valid else Qt.yellow
            item_z.setForeground(color)
            item_status.setForeground(color)

            self.table.setItem(row, 0, item_class)
            self.table.setItem(row, 1, item_conf)
            self.table.setItem(row, 2, item_z)
            self.table.setItem(row, 3, item_r)
            self.table.setItem(row, 4, item_pos)
            self.table.setItem(row, 5, item_status)

        self.table.setSortingEnabled(True)

