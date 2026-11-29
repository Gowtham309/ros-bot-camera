"""
Dedicated Dataset Recorder Page.

Features:
- Live start/stop synchronized RGB-D sequence recording.
- Real-time elapsed duration stopwatch and frame counter.
- Storage directory viewer and session manager.
- One-click snapshot capture for instant benchmarking samples.
"""

import os
import time
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFrame,
    QLabel,
    QPushButton,
    QGroupBox,
    QLineEdit,
)

from ..styles import (
    COLOR_CARD_BG,
    COLOR_BORDER,
    COLOR_CYAN,
    COLOR_GREEN,
    COLOR_RED,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FONT_MONO,
)


class RecorderPage(QWidget):
    """Dataset Recording and Benchmark Collection Management Page."""
    record_toggled = Signal(bool, str)  # (is_recording, output_dir)
    snapshot_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.is_recording = False
        self.start_time = 0.0
        self.recorded_frames = 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)

        header = QLabel("SYNCHRONIZED RGB-D DATASET RECORDER")
        header.setStyleSheet(f"color: {COLOR_CYAN}; font-size: 16px; font-weight: 700;")
        layout.addWidget(header)

        # Main Controls Card
        ctrl_card = QFrame()
        ctrl_card.setStyleSheet(f"background-color: {COLOR_CARD_BG}; border: 1px solid {COLOR_BORDER}; border-radius: 8px; padding: 16px;")
        c_layout = QVBoxLayout(ctrl_card)
        c_layout.setSpacing(16)

        # Output Directory Line
        path_layout = QHBoxLayout()
        path_layout.addWidget(QLabel("Output Storage Path:"))
        self.path_edit = QLineEdit("data/raw")
        self.path_edit.setStyleSheet(f"background-color: #101720; border: 1px solid {COLOR_BORDER}; border-radius: 4px; padding: 6px; color: {COLOR_TEXT_PRIMARY}; font-family: {FONT_MONO};")
        path_layout.addWidget(self.path_edit, 1)
        c_layout.addLayout(path_layout)

        # Stopwatch & Frame Count Metrics
        metrics_layout = QHBoxLayout()

        # Stopwatch
        timer_box = QFrame()
        timer_box.setStyleSheet(f"background-color: #101720; border: 1px solid {COLOR_BORDER}; border-radius: 6px; padding: 12px;")
        t_box_layout = QVBoxLayout(timer_box)
        t_box_layout.addWidget(QLabel("RECORDING DURATION"), 0, Qt.AlignCenter)
        self.timer_lbl = QLabel("00:00:00")
        self.timer_lbl.setStyleSheet(f"color: {COLOR_CYAN}; font-family: {FONT_MONO}; font-size: 32px; font-weight: 700;")
        t_box_layout.addWidget(self.timer_lbl, 0, Qt.AlignCenter)
        metrics_layout.addWidget(timer_box, 1)

        # Frame Counter
        count_box = QFrame()
        count_box.setStyleSheet(f"background-color: #101720; border: 1px solid {COLOR_BORDER}; border-radius: 6px; padding: 12px;")
        c_box_layout = QVBoxLayout(count_box)
        c_box_layout.addWidget(QLabel("SYNCHRONIZED FRAMES SAVED"), 0, Qt.AlignCenter)
        self.count_lbl = QLabel("0")
        self.count_lbl.setStyleSheet(f"color: {COLOR_GREEN}; font-family: {FONT_MONO}; font-size: 32px; font-weight: 700;")
        c_box_layout.addWidget(self.count_lbl, 0, Qt.AlignCenter)
        metrics_layout.addWidget(count_box, 1)

        c_layout.addLayout(metrics_layout)

        # Action Buttons (Start/Stop Recording + Single Snapshot)
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(16)

        self.btn_record = QPushButton("START RECORDING SEQUENCE")
        self.btn_record.setFixedHeight(46)
        self.btn_record.setStyleSheet(f"background-color: rgba(34, 197, 94, 0.2); color: {COLOR_GREEN}; border: 2px solid {COLOR_GREEN}; border-radius: 6px; font-size: 14px; font-weight: 700;")
        self.btn_record.clicked.connect(self._toggle_recording)
        btn_layout.addWidget(self.btn_record, 2)

        self.btn_snapshot = QPushButton("CAPTURE INSTANT SNAPSHOT")
        self.btn_snapshot.setFixedHeight(46)
        self.btn_snapshot.setStyleSheet(f"background-color: rgba(34, 211, 238, 0.2); color: {COLOR_CYAN}; border: 1px solid {COLOR_CYAN}; border-radius: 6px; font-size: 13px; font-weight: 600;")
        self.btn_snapshot.clicked.connect(lambda: self.snapshot_requested.emit())
        btn_layout.addWidget(self.btn_snapshot, 1)

        c_layout.addLayout(btn_layout)
        layout.addWidget(ctrl_card)

        # Recording Artifacts & Specifications Info Box
        info_box = QGroupBox("DATASET SPECIFICATIONS")
        info_box.setStyleSheet(f"QGroupBox {{ color: {COLOR_CYAN}; font-weight: 600; border: 1px solid {COLOR_BORDER}; border-radius: 6px; padding-top: 14px; background: {COLOR_CARD_BG}; }}")
        i_layout = QVBoxLayout(info_box)

        spec_text = (
            "Each recorded frame sequence automatically saves:\n"
            "  1. Color Image: 8-bit RGB PNG (640x480)\n"
            "  2. Raw Depth: 16-bit Depth PNG (z16 uint16, depth_scale = 0.001 m/unit)\n"
            "  3. Metric Depth: 32-bit floating point NumPy array (.npy in meters)\n"
            "  4. Sensor Telemetry: JSON with hardware timestamps, latency, and depth validity\n"
            "  5. Camera Calibration: intrinsics.json containing dynamic focal lengths and distortion model"
        )
        spec_lbl = QLabel(spec_text)
        spec_lbl.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-family: {FONT_MONO}; font-size: 12px; line-height: 1.4;")
        i_layout.addWidget(spec_lbl)
        layout.addWidget(info_box, 1)

        # Timer for duration stopwatch
        self.timer = QTimer(self)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self._update_stopwatch)

    def _toggle_recording(self):
        self.is_recording = not self.is_recording
        if self.is_recording:
            self.start_time = time.time()
            self.recorded_frames = 0
            self.btn_record.setText("STOP RECORDING (ACTIVE)")
            self.btn_record.setStyleSheet(f"background-color: rgba(239, 68, 68, 0.25); color: {COLOR_RED}; border: 2px solid {COLOR_RED}; border-radius: 6px; font-size: 14px; font-weight: 700;")
            self.timer.start()
        else:
            self.btn_record.setText("START RECORDING SEQUENCE")
            self.btn_record.setStyleSheet(f"background-color: rgba(34, 197, 94, 0.2); color: {COLOR_GREEN}; border: 2px solid {COLOR_GREEN}; border-radius: 6px; font-size: 14px; font-weight: 700;")
            self.timer.stop()

        self.record_toggled.emit(self.is_recording, self.path_edit.text().strip())

    def _update_stopwatch(self):
        elapsed = int(time.time() - self.start_time)
        hrs = elapsed // 3600
        mins = (elapsed % 3600) // 60
        secs = elapsed % 60
        self.timer_lbl.setText(f"{hrs:02d}:{mins:02d}:{secs:02d}")

    def increment_frame(self):
        """Called when a frame is written to disk."""
        if self.is_recording:
            self.recorded_frames += 1
            self.count_lbl.setText(str(self.recorded_frames))

