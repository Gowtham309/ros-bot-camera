"""
Unit Tests for Reliability & Diagnostics Subsystem.
"""

import os
import tempfile
import unittest
import numpy as np

from rover_vision.camera.realsense_camera import CameraHealth
from rover_vision.reliability.diagnostics import DiagnosticsManager


class TestDiagnosticsManager(unittest.TestCase):
    """Test suite for DiagnosticsManager."""

    def setUp(self):
        self.mgr = DiagnosticsManager(history_len=20)
        self.health = CameraHealth(
            is_connected=True,
            connection_status="CONNECTED",
            device_name="D435I",
            serial_number="261222076261",
            fps_actual=15.0,
            valid_depth_ratio=0.985,
        )

    def test_update_telemetry(self):
        snapshot = self.mgr.update(self.health, detection_lat_ms=50.0, terrain_lat_ms=60.0, object_count=2)
        self.assertEqual(len(self.mgr.sensor_fps_history), 1)
        self.assertEqual(len(self.mgr.total_latency_history), 1)
        self.assertAlmostEqual(snapshot.total_latency_ms, 110.0)
        self.assertAlmostEqual(snapshot.valid_depth_ratio, 0.985)
        self.assertEqual(snapshot.object_count, 2)

    def test_rolling_buffer_capacity(self):
        for i in range(30):
            self.mgr.update(self.health, detection_lat_ms=40.0, terrain_lat_ms=50.0, object_count=i)
        # Should be capped at history_len = 20
        self.assertEqual(len(self.mgr.total_latency_history), 20)

    def test_error_logging(self):
        self.mgr.log_error("Test frame acquisition timeout", "WARNING")
        self.assertEqual(len(self.mgr.error_logs), 1)
        self.assertEqual(self.mgr.error_logs[0]["level"], "WARNING")
        self.assertIn("timeout", self.mgr.error_logs[0]["message"])

    def test_export_report(self):
        self.mgr.update(self.health, detection_lat_ms=45.0, terrain_lat_ms=55.0, object_count=1)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            success = self.mgr.export_report(tmp_path)
            self.assertTrue(success)
            self.assertTrue(os.path.exists(tmp_path))
            self.assertGreater(os.path.getsize(tmp_path), 50)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


if __name__ == "__main__":
    unittest.main()

