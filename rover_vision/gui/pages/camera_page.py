"""
Dedicated Camera Management Page.

Features:
- Side-by-side Raw vs. Filtered Depth Stream comparison.
- Live Depth Filter Toggles: Spatial, Temporal, Hole Filling, Threshold.
- Dynamic Camera Intrinsics and Calibration Inspection.
- Stream Resolution and Framerate Specifications.
"""

from typing import Optional
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFrame,
    QLabel,
    QCheckBox,
    QPushButton,
    QComboBox,
    QGroupBox,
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
from ...camera.realsense_camera import CameraIntrinsics, CameraHealth


class CameraPage(QWidget):
    """Dedicated camera hardware configuration and filter tuning page."""
    filter_toggled = Signal(bool, bool, bool, bool)  # (spatial, temporal, hole_fill, threshold)
    reconnect_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)

        # Header Title
        title_box = QHBoxLayout()
        header = QLabel("CAMERA INTERFACE & STREAM MANAGEMENT")
        header.setStyleSheet(f"color: {COLOR_CYAN}; font-size: 16px; font-weight: 700;")
        title_box.addWidget(header)
        title_box.addStretch()

        self.reconnect_btn = QPushButton("Reconnect Camera")
        self.reconnect_btn.setObjectName("ActionBtn")
        self.reconnect_btn.setStyleSheet(f"background-color: #1E293B; border: 1px solid {COLOR_BORDER}; color: {COLOR_TEXT_PRIMARY}; padding: 6px 14px; border-radius: 4px;")
        self.reconnect_btn.clicked.connect(lambda: self.reconnect_requested.emit())
        title_box.addWidget(self.reconnect_btn)
        layout.addLayout(title_box)

        # Middle: Dual Video Feeds (Raw vs Filtered Depth)
        streams_layout = QHBoxLayout()
        streams_layout.setSpacing(12)

        # Raw Depth Box
        raw_box = QFrame()
        raw_box.setStyleSheet(f"background-color: {COLOR_CARD_BG}; border: 1px solid {COLOR_BORDER}; border-radius: 8px; padding: 6px;")
        raw_layout = QVBoxLayout(raw_box)
        raw_title = QLabel("RAW UNFILTERED DEPTH STREAM")
        raw_title.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 12px; font-weight: 600;")
        raw_layout.addWidget(raw_title)
        self.raw_display = VideoDisplayWidget()
        raw_layout.addWidget(self.raw_display)
        streams_layout.addWidget(raw_box, 1)

        # Filtered Depth Box
        filt_box = QFrame()
        filt_box.setStyleSheet(f"background-color: {COLOR_CARD_BG}; border: 1px solid {COLOR_BORDER}; border-radius: 8px; padding: 6px;")
        filt_layout = QVBoxLayout(filt_box)
        filt_title = QLabel("POST-PROCESSED & ALIGNED DEPTH STREAM")
        filt_title.setStyleSheet(f"color: {COLOR_CYAN}; font-size: 12px; font-weight: 600;")
        filt_layout.addWidget(filt_title)
        self.filt_display = VideoDisplayWidget()
        filt_layout.addWidget(self.filt_display)
        streams_layout.addWidget(filt_box, 1)

        layout.addLayout(streams_layout, 2)

        # Bottom: Filter Controls & Intrinsics Grid
        bottom_layout = QHBoxLayout()
        bottom_layout.setSpacing(12)

        # 1. Filter Toggles Panel
        filter_box = QGroupBox("REAL-TIME DEPTH FILTERS")
        filter_box.setStyleSheet(f"QGroupBox {{ color: {COLOR_CYAN}; font-weight: 600; border: 1px solid {COLOR_BORDER}; border-radius: 6px; margin-top: 8px; padding-top: 14px; background: {COLOR_CARD_BG}; }}")
        f_layout = QVBoxLayout(filter_box)

        self.cb_spatial = QCheckBox("Spatial Edge-Preserving Filter (Alpha=0.5, Delta=20)")
        self.cb_spatial.setChecked(True)
        self.cb_temporal = QCheckBox("Temporal Persistence Filter (Smooth Alpha=0.4)")
        self.cb_temporal.setChecked(True)
        self.cb_hole = QCheckBox("Hole Filling Filter (farest-from-around)")
        self.cb_hole.setChecked(True)
        self.cb_threshold = QCheckBox("Threshold Range Filter (0.15m to 6.0m)")
        self.cb_threshold.setChecked(True)

        for cb in [self.cb_spatial, self.cb_temporal, self.cb_hole, self.cb_threshold]:
            cb.stateChanged.connect(self._emit_filters)
            f_layout.addWidget(cb)
        f_layout.addStretch()
        bottom_layout.addWidget(filter_box, 1)

        # 2. Camera Intrinsics Panel
        intr_box = QGroupBox("DYNAMIC CAMERA INTRINSICS & CALIBRATION")
        intr_box.setStyleSheet(f"QGroupBox {{ color: {COLOR_CYAN}; font-weight: 600; border: 1px solid {COLOR_BORDER}; border-radius: 6px; margin-top: 8px; padding-top: 14px; background: {COLOR_CARD_BG}; }}")
        i_layout = QGridLayout(intr_box)
        i_layout.setSpacing(8)

        self.lbl_fx = QLabel("fx: --")
        self.lbl_fy = QLabel("fy: --")
        self.lbl_cx = QLabel("cx: --")
        self.lbl_cy = QLabel("cy: --")
        self.lbl_model = QLabel("Distortion Model: --")
        self.lbl_scale = QLabel("Depth Scale: 0.001000 m/unit")

        for lbl in [self.lbl_fx, self.lbl_fy, self.lbl_cx, self.lbl_cy, self.lbl_model, self.lbl_scale]:
            lbl.setStyleSheet(f"color: {COLOR_TEXT_PRIMARY}; font-family: {FONT_MONO}; font-size: 12px;")

        i_layout.addWidget(self.lbl_fx, 0, 0)
        i_layout.addWidget(self.lbl_fy, 0, 1)
        i_layout.addWidget(self.lbl_cx, 1, 0)
        i_layout.addWidget(self.lbl_cy, 1, 1)
        i_layout.addWidget(self.lbl_model, 2, 0, 1, 2)
        i_layout.addWidget(self.lbl_scale, 3, 0, 1, 2)
        bottom_layout.addWidget(intr_box, 1)

        layout.addLayout(bottom_layout, 1)

    def _emit_filters(self):
        self.filter_toggled.emit(
            self.cb_spatial.isChecked(),
            self.cb_temporal.isChecked(),
            self.cb_hole.isChecked(),
            self.cb_threshold.isChecked(),
        )

    def update_frame(self, frame_data):
        """Update raw and filtered displays."""
        if frame_data is None:
            return

        # Render raw depth
        self.raw_display.set_frame(frame_data.depth_raw_meters)

        # Render filtered depth
        if frame_data.depth_colormap is not None:
            self.filt_display.set_frame(frame_data.depth_colormap)
        else:
            self.filt_display.set_frame(frame_data.depth_image_meters)

        # Update intrinsics
        if frame_data.color_intrinsics:
            intr = frame_data.color_intrinsics
            self.lbl_fx.setText(f"fx: {intr.fx:.2f} px")
            self.lbl_fy.setText(f"fy: {intr.fy:.2f} px")
            self.lbl_cx.setText(f"cx: {intr.ppx:.2f} px")
            self.lbl_cy.setText(f"cy: {intr.ppy:.2f} px")
            self.lbl_model.setText(f"Distortion Model: {intr.model}")
            self.lbl_scale.setText(f"Depth Scale: {frame_data.depth_scale:.6f} m/unit")

