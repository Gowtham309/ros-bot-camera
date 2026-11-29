"""
Dedicated Terrain Analysis & Ground Semantic Segmentation Page.

Features:
- Large high-resolution terrain segmentation overlay viewport.
- Interactive Ground ROI Horizon slider (masks non-ground elements).
- Confidence cutoff slider controlling strictness of 'unknown' category preservation.
- Full 10-class area proportion bars with color badges.
- Live photometric and textural cue diagnostics.
"""

from typing import Optional
import numpy as np

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFrame,
    QLabel,
    QSlider,
    QGroupBox,
    QSplitter,
)

from ..styles import (
    COLOR_CARD_BG,
    COLOR_BORDER,
    COLOR_CYAN,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FONT_MONO,
)
from ..widgets.video_display import VideoDisplayWidget
from ..widgets.terrain_chart import TerrainChartWidget
from ...segmentation.terrain_segmenter import TerrainResult


class TerrainPage(QWidget):
    """Dedicated Terrain Classification and Ground Horizon Tuning Page."""
    params_changed = Signal(float, float)  # (conf_threshold, roi_top)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        header = QLabel("TERRAIN CLASSIFICATION & GROUND ROI ANALYSIS")
        header.setStyleSheet(f"color: {COLOR_CYAN}; font-size: 16px; font-weight: 700;")
        layout.addWidget(header)

        splitter = QSplitter(Qt.Horizontal)

        # Left: Large Segmentation Overlay Viewport
        left_box = QFrame()
        left_box.setStyleSheet(f"background-color: {COLOR_CARD_BG}; border: 1px solid {COLOR_BORDER}; border-radius: 8px; padding: 6px;")
        l_layout = QVBoxLayout(left_box)
        l_title = QLabel("TERRAIN SEMANTIC OVERLAY (WITH GROUND HORIZON)")
        l_title.setStyleSheet(f"color: {COLOR_CYAN}; font-size: 11px; font-weight: 700;")
        l_layout.addWidget(l_title)

        self.video_display = VideoDisplayWidget()
        l_layout.addWidget(self.video_display)
        splitter.addWidget(left_box)

        # Right: Sliders & Distribution Breakdown
        right_box = QWidget()
        right_box.setFixedWidth(420)
        r_layout = QVBoxLayout(right_box)
        r_layout.setContentsMargins(0, 0, 0, 0)
        r_layout.setSpacing(10)

        # 1. Tuning Sliders Box
        tuning_box = QGroupBox("GROUND ROI & THRESHOLDS")
        tuning_box.setStyleSheet(f"QGroupBox {{ color: {COLOR_CYAN}; font-weight: 600; border: 1px solid {COLOR_BORDER}; border-radius: 6px; padding-top: 14px; background: {COLOR_CARD_BG}; }}")
        tb_layout = QVBoxLayout(tuning_box)

        # ROI Horizon Slider
        roi_hdr = QHBoxLayout()
        roi_hdr.addWidget(QLabel("Ground Horizon Boundary:"))
        self.roi_val_lbl = QLabel("45%")
        self.roi_val_lbl.setStyleSheet(f"color: {COLOR_CYAN}; font-family: {FONT_MONO}; font-weight: 600;")
        roi_hdr.addWidget(self.roi_val_lbl, 0, Qt.AlignRight)
        tb_layout.addLayout(roi_hdr)

        self.roi_slider = QSlider(Qt.Horizontal)
        self.roi_slider.setRange(20, 80)
        self.roi_slider.setValue(45)
        self.roi_slider.valueChanged.connect(self._on_slider_changed)
        tb_layout.addWidget(self.roi_slider)

        # Confidence Cutoff Slider
        conf_hdr = QHBoxLayout()
        conf_hdr.addWidget(QLabel("Confidence Cutoff ('unknown' gate):"))
        self.conf_val_lbl = QLabel("0.40")
        self.conf_val_lbl.setStyleSheet(f"color: {COLOR_CYAN}; font-family: {FONT_MONO}; font-weight: 600;")
        conf_hdr.addWidget(self.conf_val_lbl, 0, Qt.AlignRight)
        tb_layout.addLayout(conf_hdr)

        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(10, 80)
        self.conf_slider.setValue(40)
        self.conf_slider.valueChanged.connect(self._on_slider_changed)
        tb_layout.addWidget(self.conf_slider)

        r_layout.addWidget(tuning_box)

        # 2. Distribution Breakdown Box
        dist_box = QGroupBox("TERRAIN CLASS DISTRIBUTION")
        dist_box.setStyleSheet(f"QGroupBox {{ color: {COLOR_CYAN}; font-weight: 600; border: 1px solid {COLOR_BORDER}; border-radius: 6px; padding-top: 14px; background: {COLOR_CARD_BG}; }}")
        db_layout = QVBoxLayout(dist_box)
        self.terrain_chart = TerrainChartWidget()
        db_layout.addWidget(self.terrain_chart)
        r_layout.addWidget(dist_box, 1)

        splitter.addWidget(right_box)
        layout.addWidget(splitter)

    def _on_slider_changed(self):
        roi_top = self.roi_slider.value() / 100.0
        conf = self.conf_slider.value() / 100.0
        self.roi_val_lbl.setText(f"{int(roi_top * 100)}%")
        self.conf_val_lbl.setText(f"{conf:.2f}")
        self.params_changed.emit(conf, roi_top)

    def update_terrain(self, overlay_bgr: np.ndarray, terrain_result: Optional[TerrainResult]):
        """Update segmentation overlay and distribution breakdown."""
        self.video_display.set_frame(overlay_bgr)
        if terrain_result is not None:
            self.terrain_chart.update_distribution(terrain_result)

