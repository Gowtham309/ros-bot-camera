"""
Unit Tests for PySide6 Workstation Components & Navigation.
"""

import os
import unittest
import numpy as np

# Use offscreen platform for headless unit testing
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtWidgets import QApplication, QWidget
from rover_vision.gui.widgets.video_display import VideoDisplayWidget
from rover_vision.gui.widgets.stat_badge import StatBadgeWidget
from rover_vision.gui.widgets.terrain_chart import TerrainChartWidget
from rover_vision.gui.pages.overview_page import OverviewPage
from rover_vision.gui.pages.camera_page import CameraPage
from rover_vision.gui.pages.detection_page import DetectionPage
from rover_vision.gui.pages.terrain_page import TerrainPage
from rover_vision.gui.pages.recorder_page import RecorderPage
from rover_vision.gui.pages.diagnostics_page import DiagnosticsPage
from rover_vision.gui.pages.settings_page import SettingsPage


class TestGuiWidgets(unittest.TestCase):
    """Test suite for GUI components."""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance()
        if cls.app is None:
            cls.app = QApplication([])

    def test_video_display_frame_update(self):
        widget = VideoDisplayWidget()
        dummy_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        widget.set_frame(dummy_bgr)
        self.assertIsNotNone(widget._image)
        self.assertEqual(widget._orig_w, 640)
        self.assertEqual(widget._orig_h, 480)

    def test_stat_badge(self):
        badge = StatBadgeWidget("FPS", "15.0", "Hz", "CONNECTED", "healthy")
        self.assertEqual(badge.title_label.text(), "FPS")
        self.assertEqual(badge.value_label.text(), "15.0")
        badge.set_value("20.0")
        self.assertEqual(badge.value_label.text(), "20.0")

    def test_pages_instantiation(self):
        container = QWidget()
        overview = OverviewPage(container)
        camera_p = CameraPage(container)
        detection_p = DetectionPage(container)
        terrain_p = TerrainPage(container)
        recorder_p = RecorderPage(container)
        diag_p = DiagnosticsPage(container)
        settings_p = SettingsPage(parent=container)

        self.assertIsNotNone(overview)
        self.assertIsNotNone(camera_p)
        self.assertIsNotNone(detection_p)
        self.assertIsNotNone(terrain_p)
        self.assertIsNotNone(recorder_p)
        self.assertIsNotNone(diag_p)
        self.assertIsNotNone(settings_p)

    def test_page_switching(self):
        from PySide6.QtWidgets import QStackedWidget
        stack = QStackedWidget()
        stack.addWidget(OverviewPage())
        stack.addWidget(CameraPage())
        stack.addWidget(DetectionPage())
        stack.addWidget(TerrainPage())
        stack.addWidget(RecorderPage())
        stack.addWidget(DiagnosticsPage())
        stack.addWidget(SettingsPage())

        self.assertEqual(stack.currentIndex(), 0)
        stack.setCurrentIndex(2)
        self.assertEqual(stack.currentIndex(), 2)
        stack.setCurrentIndex(5)
        self.assertEqual(stack.currentIndex(), 5)


if __name__ == "__main__":
    unittest.main()
