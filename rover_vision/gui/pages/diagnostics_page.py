"""
Dedicated Diagnostics & Performance Telemetry Page.

Features:
- Multi-channel real-time scrolling plots via PyQtGraph (FPS, Latency, Depth Validity, CPU/RAM).
- Live error log and warning console.
- Export diagnostics telemetry to JSON.
"""

import time
from typing import Optional
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFrame,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QFileDialog,
)

from ..styles import (
    COLOR_CARD_BG,
    COLOR_BORDER,
    COLOR_CYAN,
    COLOR_GREEN,
    COLOR_AMBER,
    COLOR_RED,
    COLOR_BLUE,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FONT_MONO,
)
from ..widgets.telemetry_chart import TelemetryChartWidget
from ...reliability.diagnostics import DiagnosticsManager


class DiagnosticsPage(QWidget):
    """Real-time system diagnostics and telemetry inspection page."""
    export_requested = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # Header Title with Export Button
        header_box = QHBoxLayout()
        header = QLabel("SYSTEM RELIABILITY & PERFORMANCE DIAGNOSTICS")
        header.setStyleSheet(f"color: {COLOR_CYAN}; font-size: 16px; font-weight: 700;")
        header_box.addWidget(header)
        header_box.addStretch()

        self.btn_export = QPushButton("Export Diagnostics Report (.json)")
        self.btn_export.setStyleSheet(f"background-color: #1E293B; border: 1px solid {COLOR_BORDER}; color: {COLOR_CYAN}; padding: 6px 14px; border-radius: 4px; font-weight: 600;")
        self.btn_export.clicked.connect(self._on_export_clicked)
        header_box.addWidget(self.btn_export)
        layout.addLayout(header_box)

        # 4-Plot Grid
        plots_grid = QGridLayout()
        plots_grid.setSpacing(12)

        # Plot 1: Sensor FPS vs Pipeline FPS
        self.plot_fps = TelemetryChartWidget(title="SENSOR & PIPELINE FPS", y_label="FPS", y_range=(0, 30), color=COLOR_CYAN)
        plots_grid.addWidget(self.plot_fps, 0, 0)

        # Plot 2: Total Processing Latency (ms)
        self.plot_latency = TelemetryChartWidget(title="TOTAL PIPELINE LATENCY", y_label="ms", y_range=(0, 150), color=COLOR_AMBER)
        plots_grid.addWidget(self.plot_latency, 0, 1)

        # Plot 3: Valid Depth Coverage (%)
        self.plot_validity = TelemetryChartWidget(title="VALID DEPTH COVERAGE", y_label="%", y_range=(0, 100), color=COLOR_GREEN)
        plots_grid.addWidget(self.plot_validity, 1, 0)

        # Plot 4: Host CPU Usage (%)
        self.plot_cpu = TelemetryChartWidget(title="HOST CPU UTILIZATION", y_label="%", y_range=(0, 100), color=COLOR_BLUE)
        plots_grid.addWidget(self.plot_cpu, 1, 1)

        layout.addLayout(plots_grid, 2)

        # Error and Event Log Console Table
        log_box = QFrame()
        log_box.setStyleSheet(f"background-color: {COLOR_CARD_BG}; border: 1px solid {COLOR_BORDER}; border-radius: 8px; padding: 6px;")
        lb_layout = QVBoxLayout(log_box)
        lb_title = QLabel("SYSTEM ERROR & EVENT LOG CONSOLE")
        lb_title.setStyleSheet(f"color: {COLOR_CYAN}; font-size: 11px; font-weight: 700;")
        lb_layout.addWidget(lb_title)

        self.log_table = QTableWidget()
        self.log_table.setColumnCount(3)
        self.log_table.setHorizontalHeaderLabels(["Timestamp", "Level", "Message"])
        self.log_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.log_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.log_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.log_table.verticalHeader().setVisible(False)
        lb_layout.addWidget(self.log_table)

        layout.addWidget(log_box, 1)

    def _on_export_clicked(self):
        default_name = f"diagnostics_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path, _ = QFileDialog.getSaveFileName(self, "Export Diagnostics Report", default_name, "JSON Files (*.json)")
        if path:
            self.export_requested.emit(path)

    def update_diagnostics(self, diagnostics_mgr: DiagnosticsManager):
        """Update all 4 live telemetry plots and the event log console."""
        self.plot_fps.update_data(diagnostics_mgr.pipeline_fps_history)
        self.plot_latency.update_data(diagnostics_mgr.total_latency_history)
        self.plot_validity.update_data(diagnostics_mgr.valid_depth_history)
        self.plot_cpu.update_data(diagnostics_mgr.cpu_history)

        # Update log table
        logs = list(diagnostics_mgr.error_logs)[-25:]
        self.log_table.setRowCount(len(logs))
        for row, entry in enumerate(reversed(logs)):
            t_item = QTableWidgetItem(entry["timestamp"])
            l_item = QTableWidgetItem(entry["level"])
            m_item = QTableWidgetItem(entry["message"])

            if entry["level"] == "ERROR":
                l_item.setForeground(Qt.red)
            else:
                l_item.setForeground(Qt.yellow)

            self.log_table.setItem(row, 0, t_item)
            self.log_table.setItem(row, 1, l_item)
            self.log_table.setItem(row, 2, m_item)

