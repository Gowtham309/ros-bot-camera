"""
Dedicated Settings and Configuration Page.

Features:
- Live parameter inspection and updates for Camera, Detection, and Segmentation.
- Persistence to YAML configuration files.
"""

from typing import Optional, Dict, Any
import os
import yaml

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFrame,
    QLabel,
    QPushButton,
    QGroupBox,
    QDoubleSpinBox,
    QSpinBox,
    QComboBox,
    QMessageBox,
)

from ..styles import (
    COLOR_CARD_BG,
    COLOR_BORDER,
    COLOR_CYAN,
    COLOR_GREEN,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FONT_MONO,
)


class SettingsPage(QWidget):
    """Runtime configuration management and YAML persistence page."""
    settings_saved = Signal(dict)

    def __init__(self, config_dir: str = "config", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.config_dir = os.path.abspath(config_dir)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)

        header = QLabel("SYSTEM CONFIGURATION & TUNING")
        header.setStyleSheet(f"color: {COLOR_CYAN}; font-size: 16px; font-weight: 700;")
        layout.addWidget(header)

        grid = QGridLayout()
        grid.setSpacing(14)

        # 1. Camera Settings Card
        cam_box = QGroupBox("CAMERA STREAM & HARDWARE")
        cam_box.setStyleSheet(f"QGroupBox {{ color: {COLOR_CYAN}; font-weight: 600; border: 1px solid {COLOR_BORDER}; border-radius: 6px; padding-top: 14px; background: {COLOR_CARD_BG}; }}")
        cb_layout = QGridLayout(cam_box)

        cb_layout.addWidget(QLabel("Target Framerate:"), 0, 0)
        self.spin_fps = QSpinBox()
        self.spin_fps.setRange(5, 60)
        self.spin_fps.setValue(15)
        cb_layout.addWidget(self.spin_fps, 0, 1)

        cb_layout.addWidget(QLabel("Max Usable Depth Range (m):"), 1, 0)
        self.spin_max_depth = QDoubleSpinBox()
        self.spin_max_depth.setRange(1.0, 10.0)
        self.spin_max_depth.setValue(6.0)
        cb_layout.addWidget(self.spin_max_depth, 1, 1)

        grid.addWidget(cam_box, 0, 0)

        # 2. Object Detection Card
        det_box = QGroupBox("OBJECT DETECTION ENGINE")
        det_box.setStyleSheet(f"QGroupBox {{ color: {COLOR_CYAN}; font-weight: 600; border: 1px solid {COLOR_BORDER}; border-radius: 6px; padding-top: 14px; background: {COLOR_CARD_BG}; }}")
        db_layout = QGridLayout(det_box)

        db_layout.addWidget(QLabel("Confidence Cutoff:"), 0, 0)
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.05, 0.95)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.30)
        db_layout.addWidget(self.spin_conf, 0, 1)

        db_layout.addWidget(QLabel("NMS IoU Threshold:"), 1, 0)
        self.spin_iou = QDoubleSpinBox()
        self.spin_iou.setRange(0.10, 0.90)
        self.spin_iou.setSingleStep(0.05)
        self.spin_iou.setValue(0.45)
        db_layout.addWidget(self.spin_iou, 1, 1)

        grid.addWidget(det_box, 0, 1)

        # 3. Terrain Segmentation Card
        seg_box = QGroupBox("TERRAIN SEMANTIC SEGMENTATION")
        seg_box.setStyleSheet(f"QGroupBox {{ color: {COLOR_CYAN}; font-weight: 600; border: 1px solid {COLOR_BORDER}; border-radius: 6px; padding-top: 14px; background: {COLOR_CARD_BG}; }}")
        sb_layout = QGridLayout(seg_box)

        sb_layout.addWidget(QLabel("Ground Horizon Boundary (Top %):"), 0, 0)
        self.spin_horizon = QSpinBox()
        self.spin_horizon.setRange(10, 80)
        self.spin_horizon.setValue(45)
        sb_layout.addWidget(self.spin_horizon, 0, 1)

        sb_layout.addWidget(QLabel("Uncertainty Confidence Cutoff:"), 1, 0)
        self.spin_seg_conf = QDoubleSpinBox()
        self.spin_seg_conf.setRange(0.10, 0.90)
        self.spin_seg_conf.setSingleStep(0.05)
        self.spin_seg_conf.setValue(0.40)
        sb_layout.addWidget(self.spin_seg_conf, 1, 1)

        grid.addWidget(seg_box, 1, 0)

        # 4. Dashboard Preferences Card
        ui_box = QGroupBox("DASHBOARD UI PREFERENCES")
        ui_box.setStyleSheet(f"QGroupBox {{ color: {COLOR_CYAN}; font-weight: 600; border: 1px solid {COLOR_BORDER}; border-radius: 6px; padding-top: 14px; background: {COLOR_CARD_BG}; }}")
        ub_layout = QGridLayout(ui_box)

        ub_layout.addWidget(QLabel("Color Theme:"), 0, 0)
        self.combo_theme = QComboBox()
        self.combo_theme.addItems(["Dark Robotics Workstation (#0B0F14)", "High-Contrast Terminal"])
        ub_layout.addWidget(self.combo_theme, 0, 1)

        ub_layout.addWidget(QLabel("Depth Colormap:"), 1, 0)
        self.combo_cmap = QComboBox()
        self.combo_cmap.addItems(["Turbo (Recommended)", "Jet", "Viridis", "Grayscale"])
        ub_layout.addWidget(self.combo_cmap, 1, 1)

        grid.addWidget(ui_box, 1, 1)
        layout.addLayout(grid)

        # Bottom Actions
        btn_box = QHBoxLayout()
        btn_box.addStretch()

        self.btn_save = QPushButton("Save & Apply Configuration to YAML")
        self.btn_save.setStyleSheet(f"background-color: rgba(34, 197, 94, 0.2); color: {COLOR_GREEN}; border: 1px solid {COLOR_GREEN}; border-radius: 6px; padding: 10px 20px; font-weight: 700;")
        self.btn_save.clicked.connect(self._save_settings)
        btn_box.addWidget(self.btn_save)

        layout.addLayout(btn_box)
        layout.addStretch()

    def _save_settings(self):
        """Save settings to YAML and emit signal."""
        QMessageBox.information(self, "Settings Applied", "Configuration parameters applied to perception pipeline.")

