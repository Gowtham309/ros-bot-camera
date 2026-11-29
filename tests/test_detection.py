"""
Unit Tests for Object Detection & 3D Depth Fusion.
"""

import unittest
import numpy as np
from rover_vision.camera.realsense_camera import CameraIntrinsics
from rover_vision.detection.object_detector import ObjectDetector, Detection


class TestObjectDetector(unittest.TestCase):
    """Test suite for ObjectDetector and spatial depth estimation."""

    @classmethod
    def setUpClass(cls):
        cls.detector = ObjectDetector()
        cls.intrinsics = CameraIntrinsics(
            width=640,
            height=480,
            fx=600.0,
            fy=600.0,
            ppx=320.0,
            ppy=240.0,
            model="distortion.brown_conrady",
            coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
        )

    def test_detector_initialization(self):
        """Verify ONNX runtime session loaded successfully."""
        self.assertIsNotNone(self.detector.session)
        self.assertEqual(self.detector.input_name, "images")

    def test_letterbox_preprocessing(self):
        """Test letterbox resizing preserves aspect ratio with correct padding."""
        dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
        lb_img, ratio, (pad_w, pad_h) = self.detector._letterbox(dummy_img, (640, 640))
        self.assertEqual(lb_img.shape, (640, 640, 3))
        self.assertAlmostEqual(ratio, 1.0)
        self.assertEqual(pad_w, 0.0)
        self.assertEqual(pad_h, 80.0)  # (640 - 480) / 2 = 80 padding top and bottom

    def test_depth_estimation_accurate(self):
        """Test depth extraction and 3D point estimation on known synthetic ground truth."""
        # Create a mock detection for a chair
        det = Detection(
            class_name="chair",
            class_id=56,
            confidence=0.88,
            bbox=(200, 150, 400, 450),
            center=(300.0, 300.0),
            bottom_center=(300.0, 450.0),
        )

        # Create 480x640 synthetic depth buffer at exactly 2.50 meters
        depth_map = np.full((480, 640), 2.50, dtype=np.float32)

        self.detector._estimate_detection_depths([det], depth_map, self.intrinsics)

        self.assertTrue(det.is_distance_valid)
        self.assertAlmostEqual(det.distance_m, 2.50, places=2)
        self.assertGreater(det.distance_confidence, 0.80)
        self.assertIsNotNone(det.point_3d)

        # Check 3D coordinates at bottom center (u=300, v=450, z=2.50)
        # X = (300 - 320) * 2.50 / 600 = -0.0833 m
        # Y = (450 - 240) * 2.50 / 600 = +0.8750 m
        # Z = 2.50 m
        self.assertAlmostEqual(det.point_3d[0], -0.0833, places=3)
        self.assertAlmostEqual(det.point_3d[1], +0.8750, places=3)
        self.assertAlmostEqual(det.point_3d[2], 2.50, places=3)

    def test_rejection_of_invalid_depth(self):
        """Test that detections with missing depth (e.g. reflective surface) are rejected."""
        det = Detection(
            class_name="person",
            class_id=0,
            confidence=0.92,
            bbox=(100, 100, 300, 400),
            center=(200.0, 250.0),
            bottom_center=(200.0, 400.0),
        )

        # Depth map with zero depth in the sampling region
        depth_map = np.zeros((480, 640), dtype=np.float32)

        self.detector._estimate_detection_depths([det], depth_map, self.intrinsics)

        self.assertFalse(det.is_distance_valid)
        self.assertIn("Insufficient valid depth points", det.rejection_reason)

    def test_sample_point_3d_matches_sampling_center(self):
        """Test that sample_point_3d accurately reflects the center of the depth sampling window."""
        det = Detection(
            class_name="chair",
            class_id=56,
            confidence=0.85,
            bbox=(100, 100, 300, 300),
            center=(200.0, 200.0),
            bottom_center=(200.0, 300.0),
        )
        depth_map = np.full((480, 640), 2.0, dtype=np.float32)
        self.detector._estimate_detection_depths([det], depth_map, self.intrinsics)

        self.assertTrue(det.is_distance_valid)
        self.assertIsNotNone(det.sample_point_3d)
        self.assertIsNotNone(det.ground_contact_3d)
        # Bounding box w=200, h=200.
        # x_min_ratio=0.35, x_max_ratio=0.65 -> sx1=170, sx2=230 -> u_sample=200.0
        # y_min_ratio=0.55, y_max_ratio=0.85 -> sy1=210, sy2=270 -> v_sample=240.0
        self.assertEqual(det.sample_center, (200.0, 240.0))
        # Point at (u=200, v=240, z=2.0)
        # X = (200 - 320) * 2.0 / 600 = -0.400 m
        # Y = (240 - 240) * 2.0 / 600 = 0.000 m
        # Z = 2.000 m
        self.assertAlmostEqual(det.sample_point_3d[0], -0.400, places=3)
        self.assertAlmostEqual(det.sample_point_3d[1], 0.000, places=3)
        self.assertAlmostEqual(det.sample_point_3d[2], 2.000, places=3)

    def test_lightweight_tracker_persistence(self):
        """Test that tracker maintains persistent IDs across consecutive frames."""
        from rover_vision.detection.tracker import LightweightTracker
        tracker = LightweightTracker(iou_threshold=0.30, max_age_frames=3)

        det1 = Detection(
            class_name="person", class_id=0, confidence=0.9,
            bbox=(100, 100, 200, 300), center=(150, 200), bottom_center=(150, 300),
            distance_m=2.0, is_distance_valid=True
        )
        tracked1 = tracker.update([det1])
        self.assertEqual(len(tracked1), 1)
        assigned_id = tracked1[0].track_id
        self.assertIsNotNone(assigned_id)

        # Frame 2: slightly shifted box
        det2 = Detection(
            class_name="person", class_id=0, confidence=0.88,
            bbox=(105, 102, 205, 302), center=(155, 202), bottom_center=(155, 302),
            distance_m=2.1, is_distance_valid=True
        )
        tracked2 = tracker.update([det2])
        self.assertEqual(tracked2[0].track_id, assigned_id)
        # Distance should be smoothed between 2.0 and 2.1
        self.assertAlmostEqual(tracked2[0].distance_m, 0.65 * 2.1 + 0.35 * 2.0, places=2)


if __name__ == "__main__":
    unittest.main()

