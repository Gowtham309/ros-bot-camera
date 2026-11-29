"""
Unit Tests for RealSense Camera Interface and Depth Geometry Utilities.
Tests can run in any environment (with or without camera hardware connected).
"""

import unittest
import numpy as np
from rover_vision.camera.realsense_camera import (
    CameraIntrinsics,
    RealSenseCamera,
    CameraHealth,
    FrameData,
)


class TestCameraModule(unittest.TestCase):
    """Test suite for camera intrinsics, health monitoring, and depth processing."""

    def setUp(self):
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

    def test_intrinsics_to_matrix(self):
        K = self.intrinsics.to_matrix()
        self.assertEqual(K.shape, (3, 3))
        self.assertAlmostEqual(K[0, 0], 600.0)
        self.assertAlmostEqual(K[1, 1], 600.0)
        self.assertAlmostEqual(K[0, 2], 320.0)
        self.assertAlmostEqual(K[1, 2], 240.0)
        self.assertAlmostEqual(K[2, 2], 1.0)

    def test_robust_depth_estimation_flat(self):
        """Test median depth and confidence calculation on a flat, noise-free surface."""
        cam = RealSenseCamera()
        # Create 480x640 synthetic depth buffer at exactly 1.50 meters
        depth_map = np.full((480, 640), 1.50, dtype=np.float32)

        dist, conf = cam.get_robust_depth_in_region(
            depth_map, x1=200, y1=200, x2=300, y2=300
        )
        self.assertAlmostEqual(dist, 1.50, places=3)
        self.assertGreaterEqual(conf, 0.95)

    def test_robust_depth_with_outliers(self):
        """Test outlier rejection when depth contains edge noise or zeros."""
        cam = RealSenseCamera()
        depth_map = np.full((480, 640), 2.00, dtype=np.float32)

        # Inject zeros and extreme noise (e.g. edge of object)
        depth_map[200:220, 200:300] = 0.0   # Missing depth
        depth_map[220:230, 200:300] = 8.5   # Background bleed

        dist, conf = cam.get_robust_depth_in_region(
            depth_map, x1=200, y1=200, x2=300, y2=300,
            percentile_low=15.0, percentile_high=85.0
        )
        # Should trim background bleed and ignore 0.0, returning ~2.00m
        self.assertAlmostEqual(dist, 2.00, delta=0.05)
        self.assertGreater(conf, 0.5)

    def test_robust_depth_insufficient_samples(self):
        """Test rejection when valid depth points are insufficient."""
        cam = RealSenseCamera()
        depth_map = np.zeros((480, 640), dtype=np.float32)

        dist, conf = cam.get_robust_depth_in_region(
            depth_map, x1=100, y1=100, x2=200, y2=200, min_valid_samples=15
        )
        self.assertEqual(dist, 0.0)
        self.assertEqual(conf, 0.0)

    def test_vectorized_deprojection(self):
        """Test fast vectorized deprojection against analytical pinhole geometry."""
        cam = RealSenseCamera()
        cam.color_intrinsics = self.intrinsics
        cam.align_to_color = True

        depth_map = np.zeros((480, 640), dtype=np.float32)
        # Set a target pixel (v=240, u=320) at depth 2.0m (optical center)
        depth_map[240, 320] = 2.0
        # Set a target pixel (v=120, u=440) at depth 1.0m
        # X = (440 - 320) * 1.0 / 600 = +0.20m
        # Y = (120 - 240) * 1.0 / 600 = -0.20m
        depth_map[120, 440] = 1.0

        pts, uvs = cam.deproject_depth_image(depth_map, subsample_step=1)
        self.assertEqual(len(pts), 2)

        # Check points matching by depth
        # Row 120 comes before row 240 in scanline order
        pt_row120 = pts[0]  # corresponding to (v=120, u=440, depth=1.0)
        self.assertAlmostEqual(pt_row120[0], 0.20, places=3)
        self.assertAlmostEqual(pt_row120[1], -0.20, places=3)
        self.assertAlmostEqual(pt_row120[2], 1.0, places=3)

        pt_row240 = pts[1]  # corresponding to (v=240, u=320, depth=2.0)
        self.assertAlmostEqual(pt_row240[0], 0.0, places=3)
        self.assertAlmostEqual(pt_row240[1], 0.0, places=3)
        self.assertAlmostEqual(pt_row240[2], 2.0, places=3)


if __name__ == "__main__":
    unittest.main()
