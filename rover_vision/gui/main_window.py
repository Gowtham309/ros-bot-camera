"""
Main Robotics Perception Workstation Window (PySide6).

Composes:
- Top Navigation Bar (Logo, Device state, FPS, Latency, Status pills)
- Left Collapsible Navigation Sidebar (Overview, Camera, Detection, Terrain, Recorder, Diagnostics, Settings)
- Central QStackedWidget with the 7 operational pages
- Multi-threaded asynchronous execution with CameraWorker and PerceptionWorker
- Real-time DiagnosticsManager and dataset recorder integration
"""

import os
import sys
import time
import json
import logging
from typing import Optional, Dict, Any
import numpy as np
import cv2

from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QStackedWidget,
    QPushButton,
    QLabel,
    QFrame,
    QApplication,
    QMessageBox,
)
from PySide6.QtGui import QIcon, QKeySequence, QShortcut

from .styles import (
    WORKSTATION_STYLESHEET,
    COLOR_MAIN_BG,
    COLOR_SIDEBAR_BG,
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
from .threaded_workers import CameraWorker, PerceptionWorker
from .pages.overview_page import OverviewPage
from .pages.camera_page import CameraPage
from .pages.detection_page import DetectionPage
from .pages.terrain_page import TerrainPage
from .pages.recorder_page import RecorderPage
from .pages.diagnostics_page import DiagnosticsPage
from .pages.settings_page import SettingsPage

from ..camera.realsense_camera import RealSenseCamera, FrameData, CameraHealth
from ..detection.object_detector import ObjectDetector, Detection
from ..segmentation.terrain_segmenter import TerrainSegmenter, TerrainResult
from ..reliability.diagnostics import DiagnosticsManager
from ..dataset.recorder import DatasetRecorder

logger = logging.getLogger("rover_vision.gui.main")


class PerceptionWorkstationWindow(QMainWindow):
    """
    Modern Autonomous Rover Perception Console.
    Fully responsive, dark-themed, thread-decoupled workstation.
    """

    def __init__(self, configs: Dict[str, Any], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.configs = configs
        self.setWindowTitle("TERRAIN VISION - Autonomous Rover Perception Console")
        self.resize(1600, 920)
        self.setMinimumSize(1280, 720)
        self.setStyleSheet(WORKSTATION_STYLESHEET)

        # 1. Initialize Subsystems
        self.camera = RealSenseCamera(self.configs.get("camera", {}))
        self.detector = ObjectDetector(self.configs.get("detection", {}))
        self.segmenter = TerrainSegmenter(self.configs.get("segmentation", {}))
        self.diagnostics_mgr = DiagnosticsManager(history_len=120)

        # Dataset Recorder instance
        self.recorder: Optional[DatasetRecorder] = None
        self.is_recording = False
        self.snapshot_dir = "data/snapshots"
        os.makedirs(self.snapshot_dir, exist_ok=True)

        # Cache for latest frames and results
        self.latest_frame_data: Optional[FrameData] = None
        self.latest_detections: list = []
        self.latest_terrain: Optional[TerrainResult] = None
        self.latest_annotated_rgb: Optional[np.ndarray] = None
        self.latest_terrain_overlay: Optional[np.ndarray] = None

        # 2. Build UI Layout
        self._build_ui()

        # 3. Setup Keyboard Shortcuts
        QShortcut(QKeySequence("s"), self, self._capture_quick_snapshot)
        QShortcut(QKeySequence("q"), self, self.close)

        # 4. Initialize and Start Threaded Workers
        self._init_workers()

        # 5. Periodic UI Refresh Timer (30 Hz smooth telemetry update)
        self.ui_timer = QTimer(self)
        self.ui_timer.setInterval(33)  # ~30 FPS
        self.ui_timer.timeout.connect(self._on_ui_tick)
        self.ui_timer.start()

    def _build_ui(self):
        """Construct Top Bar, Sidebar, and Central Page Stack."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        root_layout = QVBoxLayout(central_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Top Navigation Bar
        self.top_bar = self._build_top_nav_bar()
        root_layout.addWidget(self.top_bar)

        # Main Workspace (Sidebar + Page Stack)
        workspace = QWidget()
        workspace_layout = QHBoxLayout(workspace)
        workspace_layout.setContentsMargins(0, 0, 0, 0)
        workspace_layout.setSpacing(0)

        # Left Sidebar
        self.sidebar = self._build_sidebar()
        workspace_layout.addWidget(self.sidebar)

        # Stacked Pages
        self.page_stack = QStackedWidget()
        self.page_overview = OverviewPage()
        self.page_camera = CameraPage()
        self.page_detection = DetectionPage()
        self.page_terrain = TerrainPage()
        self.page_recorder = RecorderPage()
        self.page_diagnostics = DiagnosticsPage()
        self.page_settings = SettingsPage()

        self.page_stack.addWidget(self.page_overview)      # 0
        self.page_stack.addWidget(self.page_camera)        # 1
        self.page_stack.addWidget(self.page_detection)     # 2
        self.page_stack.addWidget(self.page_terrain)       # 3
        self.page_stack.addWidget(self.page_recorder)      # 4
        self.page_stack.addWidget(self.page_diagnostics)   # 5
        self.page_stack.addWidget(self.page_settings)      # 6

        workspace_layout.addWidget(self.page_stack, 1)
        root_layout.addWidget(workspace, 1)

        # Connect Page Signals
        self.page_camera.filter_toggled.connect(self._on_filters_toggled)
        self.page_camera.reconnect_requested.connect(self._on_reconnect_requested)
        self.page_detection.params_changed.connect(self._on_detection_params_changed)
        self.page_terrain.params_changed.connect(self._on_terrain_params_changed)
        self.page_recorder.record_toggled.connect(self._on_record_toggled)
        self.page_recorder.snapshot_requested.connect(self._capture_quick_snapshot)
        self.page_diagnostics.export_requested.connect(self._on_export_diagnostics)
        self.page_overview.colormap_combo.currentTextChanged.connect(self._on_colormap_changed)

    def _build_top_nav_bar(self) -> QWidget:
        """Top executive header bar with status indicators."""
        bar = QFrame()
        bar.setObjectName("TopNavBar")
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(16, 0, 16, 0)
        bar_layout.setSpacing(16)

        # Project Brand
        brand_box = QHBoxLayout()
        brand_box.setSpacing(8)
        logo_icon = QLabel("TERRAIN VISION")
        logo_icon.setStyleSheet(f"color: {COLOR_CYAN}; font-size: 15px; font-weight: 800; letter-spacing: 1px;")
        brand_box.addWidget(logo_icon)
        bar_layout.addLayout(brand_box)

        # Separator
        sep1 = QFrame()
        sep1.setFrameShape(QFrame.VLine)
        sep1.setStyleSheet(f"color: {COLOR_BORDER};")
        bar_layout.addWidget(sep1)

        # Camera Connection Badge
        self.badge_status = QLabel(" CONNECTED ")
        self.badge_status.setProperty("class", "badge-connected")
        self.badge_status.setStyleSheet(
            f"background-color: rgba(34, 197, 94, 0.15); color: {COLOR_GREEN}; "
            f"border: 1px solid {COLOR_GREEN}; border-radius: 4px; font-weight: 600; font-size: 11px; padding: 2px 8px;"
        )
        bar_layout.addWidget(self.badge_status)

        self.lbl_camera_model = QLabel("Intel RealSense D435i")
        self.lbl_camera_model.setStyleSheet(f"color: {COLOR_TEXT_PRIMARY}; font-size: 13px; font-weight: 600;")
        bar_layout.addWidget(self.lbl_camera_model)

        bar_layout.addStretch()

        # Telemetry Quick Readouts
        self.lbl_top_fps = QLabel("FPS: 15.0")
        self.lbl_top_latency = QLabel("LATENCY: -- ms")
        self.lbl_top_depth = QLabel("VALID DEPTH: --%")

        for lbl in [self.lbl_top_fps, self.lbl_top_latency, self.lbl_top_depth]:
            lbl.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-family: {FONT_MONO}; font-size: 12px;")
            bar_layout.addWidget(lbl)

        # Quick Snapshot Button
        self.btn_top_snap = QPushButton("Snapshot [s]")
        self.btn_top_snap.setStyleSheet(f"background-color: #1E293B; border: 1px solid {COLOR_BORDER}; color: {COLOR_CYAN}; border-radius: 4px; padding: 5px 12px; font-weight: 600;")
        self.btn_top_snap.clicked.connect(self._capture_quick_snapshot)
        bar_layout.addWidget(self.btn_top_snap)

        return bar

    def _build_sidebar(self) -> QWidget:
        """Left navigation sidebar with the 7 operational pages."""
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        s_layout = QVBoxLayout(sidebar)
        s_layout.setContentsMargins(0, 12, 0, 12)
        s_layout.setSpacing(4)

        nav_items = [
            ("Overview", 0),
            ("Camera Interface", 1),
            ("3D Object Detection", 2),
            ("Terrain Analysis", 3),
            ("Dataset Recorder", 4),
            ("System Diagnostics", 5),
            ("Settings & Tuning", 6),
        ]

        self.nav_buttons = []
        for name, idx in nav_items:
            btn = QPushButton(f"  {name}")
            btn.setProperty("class", "nav-btn")
            btn.setCheckable(True)
            if idx == 0:
                btn.setChecked(True)
            btn.clicked.connect(lambda checked, i=idx: self._switch_page(i))
            s_layout.addWidget(btn)
            self.nav_buttons.append(btn)

        s_layout.addStretch()

        # Footer Version
        ver_lbl = QLabel("v0.2.0 • AGX Orin Ready")
        ver_lbl.setStyleSheet(f"color: #475569; font-size: 11px; padding: 0 16px;")
        s_layout.addWidget(ver_lbl)

        return sidebar

    def _switch_page(self, page_index: int):
        """Switch active page and maintain sidebar button state."""
        self.page_stack.setCurrentIndex(page_index)
        for i, btn in enumerate(self.nav_buttons):
            btn.setChecked(i == page_index)

    def _init_workers(self):
        """Instantiate and start threaded workers."""
        # 1. Camera Worker
        self.camera_worker = CameraWorker(self.camera, self)
        self.camera_worker.frame_ready.connect(self._on_frame_ready)
        self.camera_worker.health_updated.connect(self._on_health_updated)
        self.camera_worker.camera_error.connect(self._on_camera_error)
        self.camera_worker.start()

        # 2. Perception Worker
        self.perception_worker = PerceptionWorker(self.detector, self.segmenter, self)
        self.perception_worker.perception_ready.connect(self._on_perception_ready)
        self.perception_worker.perception_error.connect(self._on_perception_error)
        self.perception_worker.start()

    @Slot(object)
    def _on_frame_ready(self, frame_data: FrameData):
        """Received fresh frame pair from camera thread."""
        self.latest_frame_data = frame_data

        # Submit to perception worker (non-blocking)
        self.perception_worker.submit_frame(frame_data)

        # Update Overview & Camera video displays
        self.page_overview.update_frame(frame_data)
        if self.page_stack.currentIndex() == 1:
            self.page_camera.update_frame(frame_data)

        # Handle active dataset recording
        if self.is_recording and self.recorder:
            self.recorder.record_frame(frame_data, self.camera.health)
            self.page_recorder.increment_frame()

    @Slot(object, object, dict)
    def _on_perception_ready(self, detections, terrain_result, latencies):
        """Received asynchronous perception outputs."""
        self.latest_detections = detections
        self.latest_terrain = terrain_result

        # Update Diagnostics
        obj_count = len(detections)
        det_lat = latencies.get("detection", 0.0)
        seg_lat = latencies.get("segmentation", 0.0)
        snapshot = self.diagnostics_mgr.update(self.camera.health, det_lat, seg_lat, obj_count)

        # Draw overlays
        if self.latest_frame_data is not None:
            self.latest_annotated_rgb = self.detector.draw_detections(self.latest_frame_data.color_image, detections)
            self.latest_terrain_overlay = self.segmenter.create_overlay(self.latest_frame_data.color_image, terrain_result)

            # Update pages
            self.page_overview.update_rgb_detections(self.latest_annotated_rgb, detections)
            self.page_overview.update_terrain(terrain_result)

            if self.page_stack.currentIndex() == 2:
                self.page_detection.update_detections(self.latest_annotated_rgb, detections)
            elif self.page_stack.currentIndex() == 3:
                self.page_terrain.update_terrain(self.latest_terrain_overlay, terrain_result)

        # Update Top Bar Telemetry
        self.lbl_top_fps.setText(f"SENSOR: {snapshot.sensor_fps:.1f} FPS  |  PIPELINE: {snapshot.pipeline_fps:.1f} FPS")
        self.lbl_top_latency.setText(f"LATENCY: {snapshot.total_latency_ms:.1f} ms")
        self.lbl_top_depth.setText(f"VALID DEPTH: {snapshot.valid_depth_ratio:.1%}")

    @Slot(object)
    def _on_health_updated(self, health: CameraHealth):
        """Update top status badge and hardware information."""
        self.page_overview.update_hardware_info(health)

        if health.connection_status == "CONNECTED":
            self.badge_status.setText(" CONNECTED ")
            self.badge_status.setStyleSheet(
                f"background-color: rgba(34, 197, 94, 0.15); color: {COLOR_GREEN}; border: 1px solid {COLOR_GREEN}; border-radius: 4px; font-weight: 600; font-size: 11px; padding: 2px 8px;"
            )
        elif health.connection_status == "WARNING":
            self.badge_status.setText(" WARNING ")
            self.badge_status.setStyleSheet(
                f"background-color: rgba(245, 158, 11, 0.15); color: {COLOR_AMBER}; border: 1px solid {COLOR_AMBER}; border-radius: 4px; font-weight: 600; font-size: 11px; padding: 2px 8px;"
            )
        else:
            self.badge_status.setText(" DISCONNECTED ")
            self.badge_status.setStyleSheet(
                f"background-color: rgba(239, 68, 68, 0.15); color: {COLOR_RED}; border: 1px solid {COLOR_RED}; border-radius: 4px; font-weight: 600; font-size: 11px; padding: 2px 8px;"
            )

    @Slot(str)
    def _on_camera_error(self, err_msg: str):
        self.diagnostics_mgr.log_error(err_msg, "ERROR")

    @Slot(str)
    def _on_perception_error(self, err_msg: str):
        self.diagnostics_mgr.log_error(err_msg, "WARNING")

    def _on_ui_tick(self):
        """Periodic UI updates for rolling plots."""
        self.page_overview.update_telemetry(self.diagnostics_mgr)
        if self.page_stack.currentIndex() == 5:
            self.page_diagnostics.update_diagnostics(self.diagnostics_mgr)

    # ---------------- Subsystem Control Slots ----------------
    def _on_filters_toggled(self, spatial, temporal, hole, thresh):
        self.camera.set_filter_state(spatial, temporal, hole, thresh)

    def _on_reconnect_requested(self):
        self.camera.reconnect()

    def _on_detection_params_changed(self, conf, iou, target_classes):
        self.perception_worker.update_detector_params(
            confidence_threshold=conf,
            iou_threshold=iou,
            target_classes=target_classes,
        )

    def _on_terrain_params_changed(self, conf, roi_top):
        self.perception_worker.update_terrain_params(
            confidence_threshold=conf,
            roi_top=roi_top,
        )

    def _on_colormap_changed(self, cmap_name: str):
        cmap_map = {
            "Turbo": cv2.COLORMAP_TURBO,
            "Jet": cv2.COLORMAP_JET,
            "Viridis": cv2.COLORMAP_VIRIDIS,
            "Grayscale": -1,
        }
        self.camera_worker.set_colormap_type(cmap_map.get(cmap_name, cv2.COLORMAP_TURBO))

    def _on_record_toggled(self, is_recording: bool, output_dir: str):
        self.is_recording = is_recording
        if is_recording:
            self.recorder = DatasetRecorder(output_dir=output_dir)
            logger.info(f"Dataset recording active -> {self.recorder.session_dir}")
        else:
            if self.recorder:
                self.recorder.close()
                self.recorder = None
                logger.info("Dataset recording closed.")

    def _capture_quick_snapshot(self):
        """Save a synchronized snapshot and telemetry JSON."""
        if self.latest_frame_data is None:
            return

        t_str = time.strftime("%Y%m%d_%H%M%S")
        prefix = f"snap_{t_str}"

        rgb_path = os.path.join(self.snapshot_dir, f"{prefix}_rgb.png")
        depth_path = os.path.join(self.snapshot_dir, f"{prefix}_depth.png")
        json_path = os.path.join(self.snapshot_dir, f"{prefix}_telemetry.json")

        cv2.imwrite(rgb_path, self.latest_frame_data.color_image)
        cv2.imwrite(depth_path, self.latest_frame_data.depth_image_raw)

        meta = {
            "timestamp": time.time(),
            "camera": self.camera.health.to_dict(),
            "detections": [d.to_dict() for d in self.latest_detections],
            "terrain": self.latest_terrain.to_dict() if self.latest_terrain else None,
        }
        with open(json_path, "w") as f:
            json.dump(meta, f, indent=2)

        logger.info(f"Saved snapshot to {rgb_path} and {json_path}")
        self.statusBar().showMessage(f"Snapshot saved: {prefix}", 3000)

    def _on_export_diagnostics(self, filepath: str):
        self.diagnostics_mgr.export_report(filepath)

    def closeEvent(self, event):
        """Clean shutdown of workers and camera pipeline."""
        logger.info("Shutting down workstation...")
        self.ui_timer.stop()
        if self.recorder:
            self.recorder.close()
        self.perception_worker.stop()
        self.camera_worker.stop()
        super().closeEvent(event)

