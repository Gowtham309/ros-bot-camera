"""
Unit Tests for Perception Pipeline and Asynchronous Scheduling.
"""

import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from rover_vision.camera.realsense_camera import FrameData, CameraHealth, CameraIntrinsics
from rover_vision.detection.object_detector import Detection
from rover_vision.pipeline.perception_pipeline import PerceptionPipeline, PerceptionOutput


class TestPerceptionPipeline(unittest.TestCase):
    """Test suite for decoupled PerceptionPipeline."""

    def setUp(self):
        self.mock_configs = {
            "pipeline": {
                "async_mode": False,
                "target_detection_fps": 10.0,
                "target_terrain_fps": 10.0,
            },
            "camera": {
                "color": {"width": 640, "height": 480, "fps": 15},
                "depth": {"width": 640, "height": 480, "fps": 15},
            },
            "detection": {
                "weights": "models/detection/yolov5n.onnx",
                "device": "cpu",
            },
            "segmentation": {
                "confidence_threshold": 0.35,
            }
        }
        self.pipeline = PerceptionPipeline(self.mock_configs)

    def test_pipeline_initialization(self):
        """Verify pipeline subsystems instantiate correctly."""
        self.assertIsNotNone(self.pipeline.camera)
        self.assertIsNotNone(self.pipeline.detector)
        self.assertIsNotNone(self.pipeline.segmenter)
        self.assertIsNotNone(self.pipeline.monitor)
        self.assertFalse(self.pipeline._is_running)

    def test_step_synchronous_with_mock_camera(self):
        """Test synchronous stepping with mock camera frame."""
        mock_frame = FrameData(
            color_image=np.full((480, 640, 3), 180, dtype=np.uint8),
            depth_image_raw=np.full((480, 640), 2000, dtype=np.uint16),
            depth_image_meters=np.full((480, 640), 2.0, dtype=np.float32),
            depth_raw_meters=np.full((480, 640), 2.0, dtype=np.float32),
            depth_colormap=np.zeros((480, 640, 3), dtype=np.uint8),
            timestamp_ms=100.0,
            system_timestamp=1000.0,
            frame_number=1,
            depth_scale=0.001,
            color_intrinsics=CameraIntrinsics(
                width=640, height=480, fx=600.0, fy=600.0,
                ppx=320.0, ppy=240.0, model="distortion.brown_conrady",
                coeffs=[0.0, 0.0, 0.0, 0.0, 0.0]
            ),
        )

        with patch.object(self.pipeline.camera, "capture_frame", return_value=mock_frame):
            output = self.pipeline.step_synchronous()
            self.assertIsNotNone(output)
            self.assertIsInstance(output, PerceptionOutput)
            self.assertEqual(output.frame_number, 1)
            self.assertIsNotNone(output.terrain)
            self.assertIsInstance(output.detections, list)
            self.assertIsNotNone(output.telemetry)


if __name__ == "__main__":
    unittest.main()
