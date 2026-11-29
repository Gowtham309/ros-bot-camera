"""
Real-Time Scrolling Telemetry Plot Widget using PyQtGraph.

Features:
- Hardware-accelerated OpenGL / Qt line plots.
- Dark workstation theme matching #0B0F14 / #151D27.
- Smooth real-time scrolling without UI stutter.
- Multi-channel plots: FPS, Latency (ms), and Valid Depth (%).
"""

from typing import Optional, List
from collections import deque
import numpy as np
import pyqtgraph as pg

from PySide6.QtWidgets import QWidget, QVBoxLayout
from ..styles import (
    COLOR_CARD_BG,
    COLOR_BORDER,
    COLOR_CYAN,
    COLOR_GREEN,
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_TEXT_SECONDARY,
    FONT_MONO,
)


class TelemetryChartWidget(QWidget):
    """Real-time scrolling telemetry plot for FPS, latency, and depth validity."""

    def __init__(
        self,
        title: str = "PIPELINE PERFORMANCE",
        y_label: str = "FPS",
        y_range: tuple = (0, 30),
        color: str = COLOR_CYAN,
        history_len: int = 100,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Configure pyqtgraph styling
        pg.setConfigOption("background", COLOR_CARD_BG)
        pg.setConfigOption("foreground", COLOR_TEXT_SECONDARY)
        pg.setConfigOptions(antialias=True)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setTitle(title, color=COLOR_CYAN, size="10pt")
        self.plot_widget.setLabel("left", y_label, color=COLOR_TEXT_SECONDARY)
        self.plot_widget.showGrid(x=True, y=True, alpha=0.15)
        self.plot_widget.setYRange(y_range[0], y_range[1], padding=0.05)
        self.plot_widget.getAxis("bottom").setStyle(showValues=False)
        self.plot_widget.getAxis("left").setStyle(tickFont=FONT_MONO)

        # Line pen
        pen = pg.mkPen(color=color, width=2.0)
        self.curve = self.plot_widget.plot(pen=pen)

        layout.addWidget(self.plot_widget)

    def update_data(self, data_series):
        """Update line curve with array or deque of values."""
        if len(data_series) > 0:
            y = np.array(data_series, dtype=np.float32)
            x = np.arange(len(y))
            self.curve.setData(x, y)
