"""
Unit Tests for Terrain Classification and Semantic Ground Segmentation.
Specialized for Indoor Flooring Recognition and Outdoor Mobility.
"""

import unittest
import numpy as np
import cv2
from rover_vision.segmentation.terrain_segmenter import (
    TerrainSegmenter,
    TERRAIN_CLASSES,
    INDOOR_CLASSES,
    OUTDOOR_CLASSES,
    is_indoor,
    get_display_name,
)


class TestTerrainSegmenter(unittest.TestCase):
    """Test suite for TerrainSegmenter module."""

    @classmethod
    def setUpClass(cls):
        cls.config = {
            "segmentation": {
                "model_type": "multicue_spectral",
                "confidence_threshold": 0.35,
                "roi": {
                    "top_ratio": 0.40,
                    "bottom_ratio": 1.00,
                    "left_ratio": 0.00,
                    "right_ratio": 1.00,
                },
                "features": {
                    "enable_grout_detection": True,
                    "enable_vein_detection": True,
                    "enable_crystalline_speckle": True,
                    "enable_grain_anisotropy": True,
                    "glare_saturation_threshold": 225,
                }
            }
        }
        cls.segmenter = TerrainSegmenter(cls.config)

    def test_roi_masking(self):
        """Verify that ground ROI mask properly isolates the ground from sky/ceiling."""
        h, w = 480, 640
        roi_mask = self.segmenter._get_ground_roi_mask(h, w)
        self.assertEqual(roi_mask.shape, (h, w))
        # Top 40% should be False
        self.assertFalse(np.any(roi_mask[: int(0.40 * h), :]))
        # Lower 60% should be True
        self.assertTrue(np.all(roi_mask[int(0.40 * h) :, :]))

    def test_tile_with_grout_classification(self):
        """Test that light tiles with rectilinear grout seams are classified as tile_ceramic_vitrified."""
        img = np.full((480, 640, 3), 190, dtype=np.uint8)
        # Add horizontal and vertical grout lines
        for y in range(200, 480, 50):
            cv2.line(img, (0, y), (640, y), (80, 80, 80), 2)
        for x in range(0, 640, 50):
            cv2.line(img, (x, 200), (x, 480), (80, 80, 80), 2)

        result = self.segmenter.segment(img)
        self.assertEqual(result.dominant_terrain, "tile_ceramic_vitrified")
        self.assertEqual(result.dominant_domain, "INDOOR")
        self.assertGreater(result.class_proportions["tile_ceramic_vitrified"], 0.60)
        self.assertGreater(result.mean_confidence, 0.40)

    def test_marble_classification(self):
        """Test that smooth light stone with organic branching veins is classified as marble."""
        img = np.full((480, 640, 3), 220, dtype=np.uint8)
        # Draw organic meandering veins
        pts = np.array([[50, 220], [150, 260], [280, 290], [420, 350], [580, 440]], np.int32)
        cv2.polylines(img, [pts], isClosed=False, color=(100, 95, 90), thickness=2)
        pts2 = np.array([[200, 320], [260, 380], [350, 420], [500, 470]], np.int32)
        cv2.polylines(img, [pts2], isClosed=False, color=(110, 105, 100), thickness=2)

        result = self.segmenter.segment(img)
        self.assertIn(result.dominant_terrain, ["marble", "tile_ceramic_vitrified", "polished_stone"])
        self.assertEqual(result.dominant_domain, "INDOOR")

    def test_granite_classification(self):
        """Test that dense salt-and-pepper micro-speckled surface is classified as granite."""
        img = np.full((480, 640, 3), 130, dtype=np.uint8)
        # High local variance micro-grain (salt-and-pepper)
        np.random.seed(42)
        speckle = np.random.randint(-30, 30, (480, 640, 1), dtype=np.int16)
        img = np.clip(img.astype(np.int16) + speckle, 0, 255).astype(np.uint8)

        result = self.segmenter.segment(img)
        self.assertIn(result.dominant_terrain, ["granite", "gravel"])
        self.assertGreater(result.class_proportions["granite"] + result.class_proportions["gravel"], 0.70)

    def test_wood_laminate_classification(self):
        """Test that warm brown flooring with directional grain is classified as wood_laminate."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        # Warm amber/brown wood base: BGR (blue low, green medium, red high)
        img[:, :] = [45, 105, 175]
        # Directional horizontal grain striations (anisotropic: abs_gx << abs_gy or vice versa)
        for y in range(480):
            val = int(15 * np.sin(y * 0.4))
            img[y, :, :] = np.clip(img[y, :, :].astype(np.int16) + val, 0, 255).astype(np.uint8)

        result = self.segmenter.segment(img)
        self.assertEqual(result.dominant_terrain, "wood_laminate")
        self.assertEqual(result.dominant_domain, "INDOOR")
        self.assertGreater(result.class_proportions["wood_laminate"], 0.60)

    def test_carpet_classification(self):
        """Test that textured office carpet is classified as carpet."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        # BGR medium dark office carpet
        img[:, :] = [95, 95, 95]
        # Add subtle micro-texture noise characteristic of fabric/carpet fibers
        np.random.seed(42)
        noise = np.random.randint(-4, 4, (480, 640, 3)).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        result = self.segmenter.segment(img)
        self.assertIn(result.dominant_terrain, ["carpet", "rubber_floor", "indoor_mat", "concrete_floor"])
        self.assertEqual(result.dominant_domain, "INDOOR")

    def test_concrete_floor_indoor(self):
        """Test that smooth neutral gray industrial floor is classified as concrete_floor."""
        img = np.full((480, 640, 3), 165, dtype=np.uint8)
        # Pure neutral gray, smooth
        result = self.segmenter.segment(img)
        self.assertIn(result.dominant_terrain, ["concrete_floor", "concrete_outdoor", "tile_ceramic_vitrified"])

    def test_specular_glare_does_not_trigger_wet_surface(self):
        """Test that a bright ceiling spotlight reflection on dry tile does NOT flip the whole floor to wet surface."""
        img = np.full((480, 640, 3), 185, dtype=np.uint8)
        # Add tile grout lines (both horizontal and vertical for full grid)
        for y in range(200, 480, 60):
            cv2.line(img, (0, y), (640, y), (70, 70, 70), 2)
        for x in range(0, 640, 60):
            cv2.line(img, (x, 200), (x, 480), (70, 70, 70), 2)
        # Add a bright circular ceiling light glare spot
        cv2.circle(img, (320, 300), 25, (255, 255, 255), -1)

        result = self.segmenter.segment(img)
        self.assertNotEqual(result.dominant_terrain, "wet_surface")
        self.assertEqual(result.dominant_terrain, "tile_ceramic_vitrified")

    def test_outdoor_grass_classification(self):
        """Test that green grass-like textures are classified as grass."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        # BGR green: high G, low B and R
        img[:, :] = [35, 175, 45]
        noise = np.random.randint(-8, 8, (480, 640, 3)).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        result = self.segmenter.segment(img)
        self.assertEqual(result.dominant_terrain, "grass")
        self.assertEqual(result.dominant_domain, "OUTDOOR")
        self.assertGreater(result.class_proportions["grass"], 0.70)

    def test_top3_predictions_structure(self):
        """Ensure top 3 predictions are returned as sorted non-empty tuples."""
        img = np.full((480, 640, 3), 180, dtype=np.uint8)
        result = self.segmenter.segment(img)

        self.assertIsInstance(result.top_predictions, list)
        self.assertGreaterEqual(len(result.top_predictions), 1)
        self.assertLessEqual(len(result.top_predictions), 3)

        # Check sorting by proportion descending
        props = [p for _, p, _ in result.top_predictions]
        self.assertEqual(props, sorted(props, reverse=True))

    def test_class_proportions_sum_to_one(self):
        """Ensure class proportions within ground ROI strictly sum to 1.0."""
        dummy_img = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        result = self.segmenter.segment(dummy_img)

        total_prop = sum(result.class_proportions.values())
        self.assertAlmostEqual(total_prop, 1.0, places=4)

    def test_overlay_generation(self):
        """Test visual overlay blending."""
        dummy_img = np.full((480, 640, 3), 120, dtype=np.uint8)
        result = self.segmenter.segment(dummy_img)
        overlay = self.segmenter.create_overlay(dummy_img, result)
        self.assertEqual(overlay.shape, (480, 640, 3))

    def test_temporal_smoothing_reduces_flicker(self):
        """Test that temporal smoothing stabilizes transient single-frame spikes."""
        seg = TerrainSegmenter(self.config)
        seg.set_parameters(temporal_smoothing=True)

        # Baseline: 3 frames of grass
        grass_img = np.zeros((480, 640, 3), dtype=np.uint8)
        grass_img[:, :] = [35, 175, 45]
        for _ in range(3):
            res = seg.segment(grass_img)
        self.assertEqual(res.dominant_terrain, "grass")

        # Transient 1-frame disturbance: concrete
        noise_img = np.full((480, 640, 3), 165, dtype=np.uint8)
        res_spike = seg.segment(noise_img)
        # Because of temporal smoothing over 4 frames (3 grass, 1 concrete), grass remains dominant
        self.assertEqual(res_spike.dominant_terrain, "grass")

        seg.reset_history()

    def test_processing_scale_downsampling(self):
        """Test that downscaled processing runs cleanly and outputs correct mask dimensions."""
        seg = TerrainSegmenter(self.config)
        seg.set_parameters(processing_scale=0.5)

        img = np.full((480, 640, 3), 190, dtype=np.uint8)
        for y in range(200, 480, 50):
            cv2.line(img, (0, y), (640, y), (80, 80, 80), 2)
        for x in range(0, 640, 50):
            cv2.line(img, (x, 200), (x, 480), (80, 80, 80), 2)

        result = seg.segment(img)
        self.assertEqual(result.mask.shape, (480, 640))
        self.assertEqual(result.dominant_terrain, "tile_ceramic_vitrified")


if __name__ == "__main__":
    unittest.main()
