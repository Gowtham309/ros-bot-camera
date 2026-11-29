"""
Reusable Stat Card and Status Badge Component for Robotics Dashboard.
"""

from typing import Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QVBoxLayout, QHBoxLayout, QLabel
from ..styles import (
    COLOR_CARD_BG,
    COLOR_BORDER,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    COLOR_CYAN,
    COLOR_GREEN,
    COLOR_AMBER,
    COLOR_RED,
    FONT_MONO,
)


class StatBadgeWidget(QFrame):
    """Compact telemetry card with title, large readout, and status badge."""

    def __init__(
        self,
        title: str,
        initial_value: str = "--",
        unit: str = "",
        status_text: Optional[str] = None,
        status_type: str = "normal",  # "normal", "healthy", "warning", "error"
        parent: Optional[QFrame] = None,
    ):
        super().__init__(parent)
        self.setObjectName("StatCard")
        self.setStyleSheet(
            f"QFrame#StatCard {{ background-color: {COLOR_CARD_BG}; border: 1px solid {COLOR_BORDER}; border-radius: 6px; padding: 6px; }}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(4)

        # Header row (Title + Optional Status Pill)
        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(0, 0, 0, 0)

        self.title_label = QLabel(title.upper())
        self.title_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 11px; font-weight: 600;")
        header_layout.addWidget(self.title_label)

        self.badge_label = QLabel()
        self.badge_label.setVisible(False)
        header_layout.addWidget(self.badge_label, 0, Qt.AlignRight)
        layout.addLayout(header_layout)

        # Value readout row
        val_layout = QHBoxLayout()
        val_layout.setContentsMargins(0, 0, 0, 0)
        val_layout.setSpacing(6)

        self.value_label = QLabel(initial_value)
        self.value_label.setStyleSheet(f"color: {COLOR_TEXT_PRIMARY}; font-family: {FONT_MONO}; font-size: 20px; font-weight: 700;")
        val_layout.addWidget(self.value_label)

        self.unit_label = QLabel(unit)
        self.unit_label.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 11px; margin-top: 6px;")
        val_layout.addWidget(self.unit_label, 0, Qt.AlignBottom)
        val_layout.addStretch()

        layout.addLayout(val_layout)

        if status_text:
            self.set_status(status_text, status_type)

    def set_value(self, val_str: str, color: Optional[str] = None):
        """Update the numeric readout."""
        self.value_label.setText(val_str)
        if color:
            self.value_label.setStyleSheet(
                f"color: {color}; font-family: {FONT_MONO}; font-size: 20px; font-weight: 700;"
            )

    def set_status(self, text: str, status_type: str = "healthy"):
        """Update status badge text and color pill."""
        self.badge_label.setText(f" {text} ")
        self.badge_label.setVisible(True)

        if status_type == "healthy":
            self.badge_label.setStyleSheet(
                f"background-color: rgba(34, 197, 94, 0.15); color: {COLOR_GREEN}; "
                f"border: 1px solid {COLOR_GREEN}; border-radius: 4px; font-size: 10px; font-weight: 600; padding: 1px 4px;"
            )
        elif status_type == "warning":
            self.badge_label.setStyleSheet(
                f"background-color: rgba(245, 158, 11, 0.15); color: {COLOR_AMBER}; "
                f"border: 1px solid {COLOR_AMBER}; border-radius: 4px; font-size: 10px; font-weight: 600; padding: 1px 4px;"
            )
        elif status_type == "error":
            self.badge_label.setStyleSheet(
                f"background-color: rgba(239, 68, 68, 0.15); color: {COLOR_RED}; "
                f"border: 1px solid {COLOR_RED}; border-radius: 4px; font-size: 10px; font-weight: 600; padding: 1px 4px;"
            )
        else:
            self.badge_label.setStyleSheet(
                f"background-color: rgba(34, 211, 238, 0.15); color: {COLOR_CYAN}; "
                f"border: 1px solid {COLOR_CYAN}; border-radius: 4px; font-size: 10px; font-weight: 600; padding: 1px 4px;"
            )

