"""
Unit Tests for Unified Perception Dashboard.
"""

import unittest
import numpy as np
from rover_vision.camera.realsense_camera import CameraHealth, CameraIntrinsics
from rover_vision.detection.object_detector import Detection
from rover_vision.segmentation.terrain_segmenter import TerrainResult
from rover_vision.visualization.dashboard import PerceptionDashboard


class TestPerceptionDashboard(unittest.TestCase):
    """Test suite for unified perception dashboard rendering."""

    def setUp(self):
        self.dashboard = PerceptionDashboard(width=1440, height=860)
        self.intrinsics = CameraIntrinsics(
            width=640,
            height=480,
            fx=600.0,
            fy=600.0,
            ppx=320.0,
            ppy=240.0,
            model="distortion.brown_conrady",
            coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
        )

    def test_dashboard_render(self):
        color_img = np.zeros((480, 640, 3), dtype=np.uint8)
        depth_color = np.zeros((480, 640, 3), dtype=np.uint8)
        depth_meters = np.full((480, 640), 1.5, dtype=np.float32)

        det = Detection(
            class_name="chair",
            class_id=56,
            confidence=0.85,
            bbox=(100, 100, 300, 400),
            center=(200.0, 250.0),
            bottom_center=(200.0, 400.0),
            distance_m=1.5,
            point_3d=np.array([-0.3, 0.4, 1.5]),
            is_distance_valid=True,
        )

        health = CameraHealth(
            is_connected=True,
            is_healthy=True,
            device_name="D435I",
            serial_number="TEST1234",
            fps_actual=15.0,
            valid_depth_ratio=0.99,
        )

        terrain = TerrainResult(
            mask=np.zeros((480, 640), dtype=np.uint8),
            confidence_map=np.full((480, 640), 0.8, dtype=np.float32),
            class_proportions={"concrete": 0.70, "unknown": 0.30},
            class_confidences={"concrete": 0.85, "unknown": 0.20},
            dominant_terrain="concrete",
            dominant_proportion=0.70,
            mean_confidence=0.75,
            ground_roi_mask=np.ones((480, 640), dtype=bool),
        )

        canvas = self.dashboard.render(
            color_image=color_img,
            depth_colormap=depth_color,
            depth_meters=depth_meters,
            detections=[det],
            terrain_result=terrain,
            health=health,
            intrinsics=self.intrinsics,
            latency_breakdown={"detection": 45.0, "segmentation": 50.0},
        )

        self.assertEqual(canvas.shape, (860, 1440, 3))
        self.assertEqual(canvas.dtype, np.uint8)

    def test_mouse_probe_mapping(self):
        """Test mouse coordinate mapping inside RGB panel."""
        # RGB panel is at x=[20, 500], y=[55, 415]
        # Click center of RGB panel: x = 20 + 240 = 260, y = 55 + 180 = 235
        self.dashboard.set_mouse_probe(260, 235)
        self.assertAlmostEqual(self.dashboard.mouse_x, 320, delta=2)
        self.assertAlmostEqual(self.dashboard.mouse_y, 240, delta=2)


if __name__ == "__main__":
    unittest.main()

