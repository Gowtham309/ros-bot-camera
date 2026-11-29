"""
Primary Overview Page: 6-Panel Robotics Perception Mission Control.

Panels:
1. RGB Camera Stream with 3D Object Bounding Boxes & Tags
2. Aligned Depth Camera Stream with Colormap Selector & Interactive Probe
3. Terrain Classification with Ground ROI & Color Mask Overlay
4. Object Detection Table (Sortable by Distance / Confidence)
5. Real-Time Telemetry & Performance Charts
6. Camera Hardware Status & Sensor Telemetry
"""

from typing import Optional, List, Dict, Any
import numpy as np
import cv2

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFrame,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QComboBox,
    QSplitter,
)

from ..styles import (
    COLOR_CARD_BG,
    COLOR_BORDER,
    COLOR_CYAN,
    COLOR_GREEN,
    COLOR_AMBER,
    COLOR_RED,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FONT_MONO,
)
from ..widgets.video_display import VideoDisplayWidget
from ..widgets.terrain_chart import TerrainChartWidget
from ..widgets.telemetry_chart import TelemetryChartWidget
from ...detection.object_detector import Detection
from ...segmentation.terrain_segmenter import TerrainResult
from ...camera.realsense_camera import CameraHealth, CameraIntrinsics


class OverviewPage(QWidget):
    """Main Mission Overview Page composing all 6 core perception panels."""
    probe_updated = Signal(int, int)  # Emits (u, v)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self.probe_u = 320
        self.probe_v = 240
        self.depth_meters_cache: Optional[np.ndarray] = None
        self.intrinsics_cache: Optional[CameraIntrinsics] = None

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(12)

        # Upper splitter: Top Row (RGB, Depth) and Bottom Row (Terrain, Telemetry, Tables)
        v_splitter = QSplitter(Qt.Vertical)
        v_splitter.setHandleWidth(4)

        # ---------------- Top Row: RGB (Panel 1) & Depth (Panel 2) ----------------
        top_row = QWidget()
        top_layout = QHBoxLayout(top_row)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(12)

        # Panel 1: RGB Camera
        self.p1_frame = self._build_card_frame("1. RGB CAMERA & 3D DETECTIONS")
        p1_inner = QVBoxLayout(self.p1_frame)
        p1_inner.setContentsMargins(8, 30, 8, 8)
        self.rgb_display = VideoDisplayWidget()
        self.rgb_display.mouse_probed.connect(self._on_mouse_probe)
        p1_inner.addWidget(self.rgb_display)
        top_layout.addWidget(self.p1_frame, 1)

        # Panel 2: Depth Camera
        self.p2_frame = self._build_card_frame("2. ALIGNED METRIC DEPTH & 3D PROBE")
        p2_inner = QVBoxLayout(self.p2_frame)
        p2_inner.setContentsMargins(8, 30, 8, 8)

        # Depth controls bar (Colormap selector + Probe readout)
        depth_ctrl = QHBoxLayout()
        depth_ctrl.setContentsMargins(0, 0, 0, 4)
        depth_ctrl.addWidget(QLabel("Colormap:"))
        self.colormap_combo = QComboBox()
        self.colormap_combo.addItems(["Turbo", "Jet", "Viridis", "Grayscale"])
        depth_ctrl.addWidget(self.colormap_combo)
        depth_ctrl.addStretch()

        self.center_depth_lbl = QLabel("Center Depth: -- m")
        self.center_depth_lbl.setStyleSheet(f"color: {COLOR_CYAN}; font-family: {FONT_MONO}; font-size: 11px;")
        depth_ctrl.addWidget(self.center_depth_lbl)
        p2_inner.addLayout(depth_ctrl)

        self.depth_display = VideoDisplayWidget()
        self.depth_display.mouse_probed.connect(self._on_mouse_probe)
        p2_inner.addWidget(self.depth_display)
        top_layout.addWidget(self.p2_frame, 1)

        v_splitter.addWidget(top_row)

        # ---------------- Bottom Row: Terrain (Panel 3), Table (Panel 4), Telemetry (Panel 5 & 6) ----------------
        bottom_row = QWidget()
        bottom_layout = QHBoxLayout(bottom_row)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(12)

        # Panel 3: Terrain Classification (Left of bottom row)
        self.p3_frame = self._build_card_frame("3. TERRAIN CLASSIFICATION")
        p3_inner = QVBoxLayout(self.p3_frame)
        p3_inner.setContentsMargins(8, 30, 8, 8)
        self.terrain_chart = TerrainChartWidget()
        p3_inner.addWidget(self.terrain_chart)
        bottom_layout.addWidget(self.p3_frame, 1)

        # Panel 4: Object Detection Table (Center of bottom row)
        self.p4_frame = self._build_card_frame("4. DETECTED OBSTACLES (SORTABLE)")
        p4_inner = QVBoxLayout(self.p4_frame)
        p4_inner.setContentsMargins(8, 30, 8, 8)

        self.obs_table = QTableWidget()
        self.obs_table.setColumnCount(5)
        self.obs_table.setHorizontalHeaderLabels(["Class", "Conf", "Axial Z", "Range R", "3D Position [X, Y, Z]"])
        self.obs_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.obs_table.setSortingEnabled(True)
        self.obs_table.verticalHeader().setVisible(False)
        p4_inner.addWidget(self.obs_table)
        bottom_layout.addWidget(self.p4_frame, 2)

        # Panel 5 & 6: Telemetry & Hardware Status (Right of bottom row)
        self.p5_frame = self._build_card_frame("5. SYSTEM TELEMETRY & HARDWARE")
        p5_inner = QVBoxLayout(self.p5_frame)
        p5_inner.setContentsMargins(8, 30, 8, 8)
        p5_inner.setSpacing(6)

        # Telemetry chart
        self.telemetry_plot = TelemetryChartWidget(title="FPS & LATENCY", y_range=(0, 35))
        p5_inner.addWidget(self.telemetry_plot, 1)

        # Hardware readout block
        hw_box = QFrame()
        hw_box.setStyleSheet(f"background-color: #101720; border: 1px solid {COLOR_BORDER}; border-radius: 4px; padding: 6px;")
        hw_layout = QGridLayout(hw_box)
        hw_layout.setContentsMargins(6, 6, 6, 6)
        hw_layout.setSpacing(4)

        self.lbl_device = QLabel("Device: RealSense D435i")
        self.lbl_usb = QLabel("USB Speed: USB 3.2")
        self.lbl_fw = QLabel("Firmware: --")
        self.lbl_res = QLabel("Resolution: 640x480 @ 15fps")
        self.lbl_cpu = QLabel("Host CPU: --%")
        self.lbl_ram = QLabel("Process RAM: -- MB")

        for lbl in [self.lbl_device, self.lbl_usb, self.lbl_fw, self.lbl_res, self.lbl_cpu, self.lbl_ram]:
            lbl.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-family: {FONT_MONO}; font-size: 11px;")

        hw_layout.addWidget(self.lbl_device, 0, 0)
        hw_layout.addWidget(self.lbl_usb, 0, 1)
        hw_layout.addWidget(self.lbl_fw, 1, 0)
        hw_layout.addWidget(self.lbl_res, 1, 1)
        hw_layout.addWidget(self.lbl_cpu, 2, 0)
        hw_layout.addWidget(self.lbl_ram, 2, 1)

        p5_inner.addWidget(hw_box)
        bottom_layout.addWidget(self.p5_frame, 1)

        v_splitter.addWidget(bottom_row)
        main_layout.addWidget(v_splitter)

    def _build_card_frame(self, title: str) -> QFrame:
        """Create a stylized workstation card frame with title."""
        frame = QFrame()
        frame.setStyleSheet(
            f"QFrame {{ background-color: {COLOR_CARD_BG}; border: 1px solid {COLOR_BORDER}; border-radius: 8px; }}"
        )
        title_lbl = QLabel(title, frame)
        title_lbl.setStyleSheet(f"color: {COLOR_CYAN}; font-size: 11px; font-weight: 700; background: transparent; border: none;")
        title_lbl.move(12, 8)
        return frame

    def _on_mouse_probe(self, u: int, v: int):
        """Synchronize crosshair probes across RGB and Depth viewports."""
        self.probe_u = u
        self.probe_v = v
        self.rgb_display.set_probe_point(u, v)
        self.depth_display.set_probe_point(u, v)
        self.probe_updated.emit(u, v)

    def update_frame(self, frame_data):
        """Update live camera streams and probe readings."""
        if frame_data is None:
            return

        self.depth_meters_cache = frame_data.depth_image_meters
        self.intrinsics_cache = frame_data.color_intrinsics

        # Update center depth reading
        h, w = frame_data.depth_image_meters.shape
        center_d = frame_data.depth_image_meters[h // 2, w // 2]
        self.center_depth_lbl.setText(f"Center Depth: {center_d:.2f} m" if center_d > 0.05 else "Center Depth: N/A")

        # Update depth display
        if frame_data.depth_colormap is not None:
            self.depth_display.set_frame(frame_data.depth_colormap)
        else:
            self.depth_display.set_frame(frame_data.depth_image_raw)

    def update_rgb_detections(self, annotated_bgr: np.ndarray, detections: List[Detection]):
        """Render annotated RGB frame and update sortable detections table."""
        self.rgb_display.set_frame(annotated_bgr)

        # Update Table Widget
        self.obs_table.setSortingEnabled(False)
        self.obs_table.setRowCount(len(detections))

        for row, det in enumerate(detections):
            # 1. Class
            item_class = QTableWidgetItem(det.class_name.upper())
            # 2. Conf
            item_conf = QTableWidgetItem(f"{det.confidence:.2f}")
            # 3. Axial Z
            dist_str = f"{det.distance_m:.2f} m" if det.is_distance_valid and det.distance_m is not None else "UNRELIABLE"
            item_z = QTableWidgetItem(dist_str)
            # 4. Range R
            range_str = f"{det.range_m:.2f} m" if det.is_distance_valid and det.range_m is not None else "N/A"
            item_r = QTableWidgetItem(range_str)
            # 5. 3D Coordinates
            pos_str = f"[{det.point_3d[0]:+.2f}, {det.point_3d[1]:+.2f}, {det.point_3d[2]:.2f}]" if det.is_distance_valid and det.point_3d is not None else "N/A"
            item_pos = QTableWidgetItem(pos_str)

            # Color coding
            color = COLOR_GREEN if det.is_distance_valid else COLOR_AMBER
            for itm in [item_class, item_conf, item_z, item_r, item_pos]:
                itm.setForeground(Qt.white)

            item_z.setForeground(Qt.green if det.is_distance_valid else Qt.yellow)

            self.obs_table.setItem(row, 0, item_class)
            self.obs_table.setItem(row, 1, item_conf)
            self.obs_table.setItem(row, 2, item_z)
            self.obs_table.setItem(row, 3, item_r)
            self.obs_table.setItem(row, 4, item_pos)

        self.obs_table.setSortingEnabled(True)

    def update_terrain(self, terrain_result: Optional[TerrainResult]):
        """Update terrain distribution bars."""
        if terrain_result is not None:
            self.terrain_chart.update_distribution(terrain_result)

    def update_telemetry(self, diagnostics_mgr):
        """Update rolling plots and hardware info labels."""
        self.telemetry_plot.update_data(diagnostics_mgr.sensor_fps_history)

        if len(diagnostics_mgr.cpu_history) > 0:
            self.lbl_cpu.setText(f"Host CPU: {diagnostics_mgr.cpu_history[-1]:.1f}%")
        if len(diagnostics_mgr.ram_history) > 0:
            self.lbl_ram.setText(f"Process RAM: {diagnostics_mgr.ram_history[-1]:.0f} MB")

    def update_hardware_info(self, health: CameraHealth):
        """Update device metadata block."""
        self.lbl_device.setText(f"Device: {health.device_name}")
        self.lbl_usb.setText(f"USB Speed: {health.usb_type_descriptor}")
        self.lbl_fw.setText(f"Firmware: {health.firmware_version}")

