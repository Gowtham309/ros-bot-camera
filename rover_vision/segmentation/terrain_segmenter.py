"""
Terrain Classification and Semantic Ground Segmentation Module.
Specialized for Indoor Flooring Recognition and Outdoor Rover Mobility.

Supported Indoor Flooring Categories:
1. Ceramic / Vitrified Tile (tile_ceramic_vitrified)
2. Marble (marble)
3. Granite (granite)
4. Polished Stone (polished_stone)
5. Concrete Floor - Indoor (concrete_floor)
6. Wood / Laminate Floor (wood_laminate)
7. Vinyl / Linoleum (vinyl_linoleum)
8. Carpet (carpet)
9. Rubber Floor (rubber_floor)
10. Indoor Mat (indoor_mat)

Supported Outdoor Categories:
- Outdoor Concrete (concrete_outdoor)
- Asphalt (asphalt)
- Grass (grass)
- Gravel (gravel)
- Sand (sand)
- Soil (soil)
- Mud (mud)
- Wet Surface (wet_surface)

Uncertainty Category:
- Unknown / Other (unknown) - explicitly preserved when confidence is below threshold.
"""

import os
import time
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import cv2

logger = logging.getLogger("rover_vision.segmentation")

# Comprehensive Terrain Taxonomy Mapping
TERRAIN_CLASSES: Dict[int, str] = {
    0: "unknown",
    1: "concrete_outdoor",
    2: "asphalt",
    3: "grass",
    4: "gravel",
    5: "sand",
    6: "soil",
    7: "mud",
    8: "wet_surface",
    9: "tile_ceramic_vitrified",
    10: "carpet",
    11: "marble",
    12: "granite",
    13: "polished_stone",
    14: "concrete_floor",
    15: "wood_laminate",
    16: "vinyl_linoleum",
    17: "rubber_floor",
    18: "indoor_mat",
}

# Domain Category Sets
INDOOR_CLASSES = {
    "tile_ceramic_vitrified",
    "carpet",
    "marble",
    "granite",
    "polished_stone",
    "concrete_floor",
    "wood_laminate",
    "vinyl_linoleum",
    "rubber_floor",
    "indoor_mat",
}

OUTDOOR_CLASSES = {
    "concrete_outdoor",
    "asphalt",
    "grass",
    "gravel",
    "sand",
    "soil",
    "mud",
    "wet_surface",
}

# Human-Readable Display Names
CLASS_DISPLAY_NAMES: Dict[str, str] = {
    "unknown": "Unknown / Other",
    "concrete_outdoor": "Outdoor Concrete",
    "asphalt": "Asphalt",
    "grass": "Grass",
    "gravel": "Gravel",
    "sand": "Sand",
    "soil": "Soil",
    "mud": "Mud",
    "wet_surface": "Wet Surface",
    "tile_ceramic_vitrified": "Tile (Ceramic/Vitrified)",
    "carpet": "Carpet",
    "marble": "Marble",
    "granite": "Granite",
    "polished_stone": "Polished Stone",
    "concrete_floor": "Concrete Floor (Indoor)",
    "wood_laminate": "Wood / Laminate Floor",
    "vinyl_linoleum": "Vinyl / Linoleum",
    "rubber_floor": "Rubber Floor",
    "indoor_mat": "Indoor Mat",
}

DEFAULT_CLASS_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (128, 128, 128),    # Unknown: Slate Gray
    1: (215, 215, 215),    # Concrete Outdoor: Light Gray
    2: (60, 60, 60),       # Asphalt: Dark Charcoal
    3: (35, 180, 35),      # Grass: Bright Green
    4: (180, 160, 130),    # Gravel: Pebble Tan
    5: (80, 215, 240),     # Sand: Warm Sandy Yellow
    6: (40, 90, 150),      # Soil: Earth Brown
    7: (20, 45, 90),       # Mud: Dark Muddy Brown
    8: (240, 180, 50),     # Wet Surface: Specular Cyan
    9: (230, 200, 110),    # Tile: Azure Light Ceramic
    10: (150, 80, 140),    # Carpet: Plum / Muted Purple
    11: (240, 230, 210),   # Marble: Carrara Off-White
    12: (140, 120, 100),   # Granite: Bronze-Charcoal Speckle
    13: (200, 175, 160),   # Polished Stone: Honed Limestone
    14: (180, 180, 175),   # Concrete Floor (Indoor): Industrial Screed Gray
    15: (50, 120, 190),    # Wood / Laminate: Warm Amber Wood
    16: (190, 190, 130),   # Vinyl / Linoleum: Pale Resilient Olive
    17: (80, 80, 80),      # Rubber Floor: Matte Dark Rubber
    18: (100, 150, 180),   # Indoor Mat: Denim Blue Runner
}


def is_indoor(class_name: str) -> bool:
    """Check if a terrain category belongs to indoor environments."""
    return class_name in INDOOR_CLASSES


def get_display_name(class_name: str) -> str:
    """Get professional human-readable title for a class."""
    return CLASS_DISPLAY_NAMES.get(class_name, class_name.replace("_", " ").title())


@dataclass
class TerrainResult:
    """Output structure of the terrain segmentation module."""
    mask: np.ndarray                                               # (H, W) uint8 array of class IDs (0..18)
    confidence_map: np.ndarray                                     # (H, W) float32 array of pixel-level confidence scores
    class_proportions: Dict[str, float]                            # Proportion of ground ROI occupied by each class (sums to 1.0)
    class_confidences: Dict[str, float]                            # Mean confidence for each present class
    dominant_terrain: str                                          # Name of the class with highest area in ground ROI
    dominant_proportion: float                                     # Area ratio of dominant terrain [0.0 - 1.0]
    mean_confidence: float                                         # Overall mean confidence across ground ROI
    ground_roi_mask: np.ndarray                                    # (H, W) bool mask of evaluated ground area
    dominant_domain: str = "UNKNOWN"                               # "INDOOR", "OUTDOOR", or "UNKNOWN"
    top_predictions: List[Tuple[str, float, float]] = field(default_factory=list)  # Top 3 (class_name, proportion, confidence)
    inference_time_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dominant_terrain": self.dominant_terrain,
            "dominant_domain": self.dominant_domain,
            "dominant_display": get_display_name(self.dominant_terrain),
            "dominant_proportion": round(float(self.dominant_proportion), 3),
            "mean_confidence": round(float(self.mean_confidence), 3),
            "inference_time_ms": round(float(self.inference_time_ms), 2),
            "top_predictions": [
                {
                    "class": c,
                    "display": get_display_name(c),
                    "proportion": round(float(p), 3),
                    "confidence": round(float(cf), 3),
                    "domain": "INDOOR" if is_indoor(c) else ("OUTDOOR" if c in OUTDOOR_CLASSES else "UNKNOWN"),
                }
                for c, p, cf in self.top_predictions
            ],
            "class_proportions": {k: round(float(v), 3) for k, v in self.class_proportions.items()},
            "class_confidences": {k: round(float(v), 3) for k, v in self.class_confidences.items()},
        }


class TerrainSegmenter:
    """
    Robust Semantic Terrain Segmenter for Ground Rover Mobility.
    Extracts multi-scale photometric, colorimetric, and textural cues to classify
    indoor flooring materials and outdoor terrain without fabricated friction assumptions.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        seg_cfg = self.config.get("segmentation", {})

        self.model_type = seg_cfg.get("model_type", "multicue_spectral")
        self.conf_thresh = float(seg_cfg.get("confidence_threshold", 0.38))
        self.patch_size = int(seg_cfg.get("patch_size", 8))

        # Ground Region of Interest (ROI) boundaries
        roi_cfg = seg_cfg.get("roi", {})
        self.roi_top = float(roi_cfg.get("top_ratio", 0.45))
        self.roi_bottom = float(roi_cfg.get("bottom_ratio", 1.00))
        self.roi_left = float(roi_cfg.get("left_ratio", 0.00))
        self.roi_right = float(roi_cfg.get("right_ratio", 1.00))

        # Advanced indoor flooring feature toggles
        feat_cfg = seg_cfg.get("features", {})
        self.enable_grout = feat_cfg.get("enable_grout_detection", True)
        self.enable_veins = feat_cfg.get("enable_vein_detection", True)
        self.enable_granite = feat_cfg.get("enable_crystalline_speckle", True)
        self.enable_wood = feat_cfg.get("enable_grain_anisotropy", True)
        self.glare_thresh = float(feat_cfg.get("glare_saturation_threshold", 225))

        # Colors for visualization
        color_cfg = seg_cfg.get("class_colors", {})
        self.class_colors = {}
        for cid, default_color in DEFAULT_CLASS_COLORS.items():
            if cid in color_cfg:
                self.class_colors[cid] = tuple(color_cfg[cid])
            else:
                self.class_colors[cid] = default_color

        # Embedded Performance & Temporal Smoothing (Jetson Nano)
        self.processing_scale = float(seg_cfg.get("processing_scale", 1.0))
        self.temporal_smoothing = bool(seg_cfg.get("temporal_smoothing", False))
        self.temporal_window = int(seg_cfg.get("temporal_window", 5))
        self._history = deque(maxlen=self.temporal_window)

        logger.info(
            f"TerrainSegmenter initialized (Engine: {self.model_type}, "
            f"Classes: {len(TERRAIN_CLASSES)}, ConfThresh: {self.conf_thresh:.2f}, "
            f"ROI Top: {self.roi_top:.2%}, Scale: {self.processing_scale:.2f})"
        )

    def set_parameters(
        self,
        confidence_threshold: Optional[float] = None,
        roi_top: Optional[float] = None,
        temporal_smoothing: Optional[bool] = None,
        processing_scale: Optional[float] = None,
    ):
        """Update segmentation thresholds and ground ROI at runtime."""
        if confidence_threshold is not None:
            self.conf_thresh = float(np.clip(confidence_threshold, 0.10, 0.90))
        if roi_top is not None:
            self.roi_top = float(np.clip(roi_top, 0.10, 0.90))
        if temporal_smoothing is not None:
            self.temporal_smoothing = bool(temporal_smoothing)
        if processing_scale is not None:
            self.processing_scale = float(np.clip(processing_scale, 0.25, 1.0))
        logger.info(
            f"Terrain parameters updated: ConfThresh={self.conf_thresh:.2f}, "
            f"RoiTop={self.roi_top:.2%}, TemporalSmooth={self.temporal_smoothing}, Scale={self.processing_scale:.2f}"
        )

    def reset_history(self):
        """Clear temporal smoothing history buffer."""
        self._history.clear()

    def _get_ground_roi_mask(self, h: int, w: int) -> np.ndarray:
        """Create a boolean mask indicating the ground Region of Interest."""
        mask = np.zeros((h, w), dtype=bool)
        y1 = int(np.clip(self.roi_top * h, 0, h - 1))
        y2 = int(np.clip(self.roi_bottom * h, 0, h))
        x1 = int(np.clip(self.roi_left * w, 0, w - 1))
        x2 = int(np.clip(self.roi_right * w, 0, w))
        mask[y1:y2, x1:x2] = True
        return mask

    def segment(self, color_image: np.ndarray, depth_meters: Optional[np.ndarray] = None) -> TerrainResult:
        """
        Segment the visible ground into terrain classes.
        Returns TerrainResult containing masks, class proportions, and confidence scores.
        """
        t_start = time.time()
        h, w = color_image.shape[:2]

        # 1. Generate Ground ROI Mask coordinates
        ground_roi = self._get_ground_roi_mask(h, w)
        mask = np.zeros((h, w), dtype=np.uint8)
        conf_map = np.zeros((h, w), dtype=np.float32)

        # 2. Extract multi-cue perceptual features strictly on ground ROI slice
        y1 = int(np.clip(self.roi_top * h, 0, h - 1))
        y2 = int(np.clip(self.roi_bottom * h, 0, h))
        x1 = int(np.clip(self.roi_left * w, 0, w - 1))
        x2 = int(np.clip(self.roi_right * w, 0, w))

        roi_h = y2 - y1
        roi_w = x2 - x1

        if roi_h > 0 and roi_w > 0:
            roi_bgr = color_image[y1:y2, x1:x2]

            # Embedded downsampling optimization (if configured < 1.0)
            if self.processing_scale < 0.99:
                proc_w = max(16, int(roi_w * self.processing_scale))
                proc_h = max(16, int(roi_h * self.processing_scale))
                proc_bgr = cv2.resize(roi_bgr, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR)
            else:
                proc_bgr = roi_bgr
                proc_w, proc_h = roi_w, roi_h

            roi_proc_mask, roi_proc_conf = self._classify_roi(proc_bgr)

            if self.processing_scale < 0.99:
                roi_mask = cv2.resize(roi_proc_mask, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
                roi_conf = cv2.resize(roi_proc_conf, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
            else:
                roi_mask = roi_proc_mask
                roi_conf = roi_proc_conf

            mask[y1:y2, x1:x2] = roi_mask
            conf_map[y1:y2, x1:x2] = roi_conf

        # 3. Calculate Class Proportions and Statistics in Ground ROI
        class_proportions = {name: 0.0 for name in TERRAIN_CLASSES.values()}
        class_confidences = {name: 0.0 for name in TERRAIN_CLASSES.values()}

        ground_pixels = np.count_nonzero(ground_roi)
        if ground_pixels > 0:
            roi_classes = mask[ground_roi]
            roi_confs = conf_map[ground_roi]

            for cid, cname in TERRAIN_CLASSES.items():
                match_mask = (roi_classes == cid)
                count = np.count_nonzero(match_mask)
                prop = count / float(ground_pixels)
                class_proportions[cname] = float(prop)

                if count > 0:
                    class_confidences[cname] = float(np.mean(roi_confs[match_mask]))
                else:
                    class_confidences[cname] = 0.0

            # Apply temporal smoothing over sliding window (if enabled)
            if self.temporal_smoothing:
                self._history.append(class_proportions)
                eval_props = {}
                for cname in TERRAIN_CLASSES.values():
                    eval_props[cname] = float(np.mean([hist[cname] for hist in self._history]))
            else:
                eval_props = class_proportions

            # Sorted non-unknown classes by proportion
            sorted_props = sorted(
                [(name, prop) for name, prop in eval_props.items() if name != "unknown"],
                key=lambda x: x[1],
                reverse=True,
            )

            # Determine dominant terrain (must exceed 15% presence, else unknown)
            if len(sorted_props) > 0 and sorted_props[0][1] >= 0.15:
                dominant_terrain, dominant_prop = sorted_props[0]
            else:
                dominant_terrain = "unknown"
                dominant_prop = eval_props["unknown"]

            # Compute Top 3 Predicted Terrain Categories
            top_predictions = []
            for name, prop in sorted_props[:3]:
                if prop > 0.01:
                    conf = class_confidences.get(name, 0.0)
                    top_predictions.append((name, prop, conf))

            if len(top_predictions) == 0:
                top_predictions.append(("unknown", class_proportions["unknown"], class_confidences.get("unknown", 0.0)))

            # Determine domain
            if is_indoor(dominant_terrain):
                dominant_domain = "INDOOR"
            elif dominant_terrain in OUTDOOR_CLASSES:
                dominant_domain = "OUTDOOR"
            else:
                dominant_domain = "UNKNOWN"

            mean_conf = float(np.mean(roi_confs))
        else:
            dominant_terrain = "unknown"
            dominant_prop = 1.0
            dominant_domain = "UNKNOWN"
            top_predictions = [("unknown", 1.0, 0.0)]
            mean_conf = 0.0

        t_elapsed_ms = (time.time() - t_start) * 1000.0

        return TerrainResult(
            mask=mask,
            confidence_map=conf_map,
            class_proportions=class_proportions,
            class_confidences=class_confidences,
            dominant_terrain=dominant_terrain,
            dominant_proportion=dominant_prop,
            dominant_domain=dominant_domain,
            mean_confidence=mean_conf,
            top_predictions=top_predictions,
            ground_roi_mask=ground_roi,
            inference_time_ms=t_elapsed_ms,
        )

    def _classify_roi(self, roi_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Multi-cue spectral, colorimetric, and textural semantic classification on ground ROI.
        Extracts calibrated class scores across:
        - CIE-Lab, HSV colorimetric channels
        - Multi-scale gradient roughness and isotropic variance
        - Rectilinear tile grout line detection
        - Organic marble vein variegation tracking
        - Crystalline salt-and-pepper granite grain
        - Directional wood grain anisotropy
        - Specular glare bloom separation (distinguishing ceiling lights from wet floors)
        """
        h, w = roi_bgr.shape[:2]
        output_mask = np.zeros((h, w), dtype=np.uint8)
        output_conf = np.zeros((h, w), dtype=np.float32)

        # ---------------- 1. Color Space Representations ----------------
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

        H = hsv[:, :, 0].astype(np.float32)  # Hue [0 - 179]
        S = hsv[:, :, 1].astype(np.float32)  # Saturation [0 - 255]
        V = hsv[:, :, 2].astype(np.float32)  # Value [0 - 255]

        L = lab[:, :, 0].astype(np.float32)  # Lightness [0 - 255]
        A = lab[:, :, 1].astype(np.float32)  # Green-Red [0 - 255, neutral ~ 128]
        B = lab[:, :, 2].astype(np.float32)  # Blue-Yellow [0 - 255, neutral ~ 128]

        # ---------------- 2. Texture & Gradient Roughness ----------------
        laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        texture_energy = np.abs(laplacian)
        texture_smooth = cv2.GaussianBlur(texture_energy, (7, 7), 2.0)

        # ---------------- 3. Specular Glare & Reflection Bloom Handling ----------------
        glare_mask = (V > self.glare_thresh) & (S < 35.0)
        glare_density = cv2.blur(glare_mask.astype(np.float32), (17, 17))
        wet_puddle_cue = (glare_density > 0.04) & (L < 115.0)

        # ---------------- 4. Tile Grout Line & Grid Pattern Detection ----------------
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        abs_gx = np.abs(sobel_x)
        abs_gy = np.abs(sobel_y)

        # Morphological line detection for rectilinear seams
        k_horiz = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
        k_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
        edge_bin = ((abs_gx > 18.0) | (abs_gy > 18.0)).astype(np.uint8)
        lines_h = cv2.morphologyEx(edge_bin, cv2.MORPH_OPEN, k_horiz)
        lines_v = cv2.morphologyEx(edge_bin, cv2.MORPH_OPEN, k_vert)
        grout_lines = (lines_h | lines_v)

        dist_to_grout = cv2.distanceTransform((1 - grout_lines).astype(np.uint8), cv2.DIST_L2, 5)
        near_grout = np.exp(-0.5 * np.clip(dist_to_grout / 45.0, 0.0, 8.0) ** 2)

        ground_pixel_count = max(h * w, 1)
        h_density = float(np.count_nonzero(lines_h)) / ground_pixel_count
        v_density = float(np.count_nonzero(lines_v)) / ground_pixel_count
        grid_present = 1.0 if (h_density > 0.002 and v_density > 0.002) else 0.0
        tile_grid_score = np.maximum(near_grout, grid_present)

        # ---------------- 5. Marble Vein Variegation Detection ----------------
        # Marble: high-lightness smooth base with meandering organic low-frequency veins
        # Black top-hat extracts dark thin filaments on lighter background
        k_tophat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k_tophat)
        vein_intensity = cv2.GaussianBlur(tophat.astype(np.float32), (5, 5), 1.5)
        # Vein presence score: prominent top-hat on smooth, low-grain surface
        marble_vein_score = np.clip((vein_intensity - 3.0) / 15.0, 0.0, 1.0) * np.exp(-0.5 * (texture_smooth / 7.0) ** 2)

        # ---------------- 6. Granite Crystalline Speckle (Local Micro-Variance) ----------------
        # Granite: dense, isotropic salt-and-pepper micro-grain with high local variance in 3x3
        gray_f = gray.astype(np.float32)
        mean_local = cv2.boxFilter(gray_f, -1, (3, 3))
        sq_mean_local = cv2.boxFilter(gray_f ** 2, -1, (3, 3))
        local_var = np.maximum(sq_mean_local - mean_local ** 2, 0.0)
        local_std = np.sqrt(local_var)
        granite_speckle = cv2.GaussianBlur(local_std, (5, 5), 1.5)

        # ---------------- 7. Wood / Laminate Directional Grain Anisotropy ----------------
        # Wood planks exhibit strong directional gradient preference along grain lines
        gx_smooth = cv2.blur(abs_gx, (15, 15))
        gy_smooth = cv2.blur(abs_gy, (15, 15))
        anisotropy = np.abs(gx_smooth - gy_smooth) / (gx_smooth + gy_smooth + 1e-4)
        anisotropy_smooth = cv2.GaussianBlur(anisotropy, (7, 7), 1.5)

        # ---------------- 8. Calibrated Likelihood Functions Across All 18 Classes ----------------

        # Outdoor Class 1: Concrete Outdoor (medium-light neutral gray, moderate texture)
        score_concrete_outdoor = (
            np.exp(-0.5 * ((L - 170.0) / 40.0) ** 2) *
            np.exp(-0.5 * (S / 28.0) ** 2) *
            np.exp(-0.5 * ((texture_smooth - 6.0) / 6.0) ** 2) *
            (1.0 - 0.80 * tile_grid_score)
        )

        # Outdoor Class 2: Asphalt (dark neutral charcoal, uniform fine grit)
        score_asphalt = (
            np.exp(-0.5 * ((L - 65.0) / 25.0) ** 2) *
            np.exp(-0.5 * (S / 30.0) ** 2) *
            np.exp(-0.5 * ((texture_smooth - 8.0) / 8.0) ** 2)
        )

        # Outdoor Class 3: Grass (distinct green hue [35-85], moderate-high saturation, green A < 122)
        score_grass = (
            np.exp(-0.5 * ((H - 58.0) / 18.0) ** 2) *
            (1.0 - np.exp(-0.5 * (S / 35.0) ** 2)) *
            (1.0 / (1.0 + np.exp((A - 122.0) / 4.0)))
        )

        # Outdoor Class 4: Gravel (coarse loose aggregate with large macro edges, high texture energy)
        score_gravel = (
            (1.0 / (1.0 + np.exp(-(texture_smooth - 22.0) / 4.0))) *      # Requires coarse macro roughness
            0.65 * np.exp(-0.5 * ((L - 120.0) / 45.0) ** 2) *
            np.exp(-0.5 * (S / 45.0) ** 2)
        )

        # Outdoor Class 5: Sand (warm yellowish-tan hue [16-35], positive B > 136, low-medium texture)
        score_sand = (
            np.exp(-0.5 * ((H - 24.0) / 10.0) ** 2) *
            np.exp(-0.5 * ((L - 165.0) / 38.0) ** 2) *
            (1.0 / (1.0 + np.exp(-(B - 136.0) / 5.0))) *
            np.exp(-0.5 * (texture_smooth / 14.0) ** 2)
        )

        # Outdoor Class 6: Soil (earthy brown, hue [12-28], low-medium L: 50-115, positive B)
        score_soil = (
            np.exp(-0.5 * ((H - 18.0) / 9.0) ** 2) *
            np.exp(-0.5 * ((L - 85.0) / 32.0) ** 2) *
            np.exp(-0.5 * ((S - 60.0) / 32.0) ** 2) *
            (1.0 / (1.0 + np.exp(-(B - 132.0) / 5.0)))
        )

        # Outdoor Class 7: Mud (dark saturated earth, very low L: 25-60, smooth sheen)
        score_mud = (
            np.exp(-0.5 * ((L - 42.0) / 20.0) ** 2) *
            np.exp(-0.5 * ((H - 16.0) / 11.0) ** 2) *
            np.exp(-0.5 * ((S - 40.0) / 28.0) ** 2) *
            np.exp(-0.5 * (texture_smooth / 9.0) ** 2)
        )

        # Outdoor Class 8: Wet Surface (liquid sheen with dark base reflection)
        score_wet = (
            (1.0 / (1.0 + np.exp(-(glare_density - 0.05) * 40.0))) *
            np.exp(-0.5 * ((L - 80.0) / 45.0) ** 2)  # Wet surfaces darken the underlying substrate
        )

        # Indoor Class 9: Tile (Ceramic/Vitrified)
        # Rectilinear tile grid lines, smooth glaze, light-to-medium L: 110-245, low saturation
        score_tile = (
            np.exp(-0.5 * ((L - 175.0) / 50.0) ** 2) *
            np.exp(-0.5 * (S / 40.0) ** 2) *
            np.exp(-0.5 * (texture_smooth / 7.0) ** 2) *
            (0.15 + 0.85 * tile_grid_score) *  # Strongly promoted by rectilinear tile grid
            (1.0 - marble_vein_score * 0.7)
        )

        # Indoor Class 10: Carpet
        # Office carpet: diffuse fibrous scattering, zero specular glare, uniform micro-roughness
        score_carpet = (
            np.exp(-0.5 * ((L - 105.0) / 40.0) ** 2) *
            np.exp(-0.5 * (S / 50.0) ** 2) *
            (1.0 - np.exp(-0.5 * (texture_smooth / 4.0) ** 2)) *  # Requires micro-fiber texture
            np.exp(-0.5 * (texture_smooth / 22.0) ** 2) *
            (1.0 - np.clip(glare_density * 15.0, 0.0, 1.0)) *     # Zero specular reflection
            np.exp(-0.5 * (granite_speckle / 18.0) ** 2)
        )

        # Indoor Class 11: Marble
        # Smooth polished base with organic branching vein variegation
        score_marble = (
            np.exp(-0.5 * ((L - 215.0) / 35.0) ** 2) *
            np.exp(-0.5 * (S / 35.0) ** 2) *
            np.exp(-0.5 * (texture_smooth / 6.0) ** 2) *
            (0.15 + 0.85 * np.clip(marble_vein_score * 4.0, 0.0, 1.0)) *  # Driven by veins
            (1.0 - 0.75 * tile_grid_score)                                 # Non-rectilinear
        )

        # Indoor Class 12: Granite
        # Crystalline salt-and-pepper micro-speckle (high local variance, isotropic micro-grain)
        score_granite = (
            (1.0 / (1.0 + np.exp(-(granite_speckle - 8.0) / 2.0))) *      # High local micro-std
            np.exp(-0.5 * ((L - 130.0) / 60.0) ** 2) *
            np.exp(-0.5 * (S / 40.0) ** 2) *
            (1.0 - np.clip(anisotropy_smooth * 2.0, 0.0, 1.0))            # Isotropic
        )

        # Indoor Class 13: Polished Stone
        # Honed natural limestone / uniform stone slab: smooth, high specular sheen, absence of veins
        score_polished_stone = (
            np.exp(-0.5 * ((L - 180.0) / 38.0) ** 2) *
            np.exp(-0.5 * (S / 30.0) ** 2) *
            np.exp(-0.5 * (texture_smooth / 5.0) ** 2) *
            np.exp(-0.5 * (granite_speckle / 6.0) ** 2) *
            (0.15 + 0.85 * np.clip(glare_density * 12.0, 0.0, 1.0)) *     # Requires specular gloss / polish
            (1.0 - 0.80 * tile_grid_score) *                              # Suppressed if tile grid exists
            (1.0 - marble_vein_score * 0.8)
        )

        # Indoor Class 14: Concrete Floor (Indoor)
        # Industrial screed / unglazed concrete: uniform neutral gray (S < 20), smooth to light texture, matte
        score_concrete_floor = (
            np.exp(-0.5 * ((L - 155.0) / 28.0) ** 2) *
            np.exp(-0.5 * (S / 15.0) ** 2) *
            np.exp(-0.5 * (texture_smooth / 6.5) ** 2) *
            np.exp(-0.5 * (granite_speckle / 7.0) ** 2) *
            (1.0 - 0.80 * tile_grid_score) *                              # Suppressed if tile grid exists
            (1.0 - marble_vein_score * 0.8) *
            (1.0 - np.clip(glare_density * 5.0, 0.0, 1.0))                # Matte, low specular reflection
        )

        # Indoor Class 15: Wood / Laminate Floor
        # Warm timber hues (H: 10-32, B > 132), directional grain anisotropy along planks
        score_wood_laminate = (
            np.exp(-0.5 * ((H - 20.0) / 9.0) ** 2) *
            (1.0 / (1.0 + np.exp(-(B - 132.0) / 4.0))) *                  # Positive warm yellow-brown
            (1.0 - np.exp(-0.5 * (S / 25.0) ** 2)) *                      # Non-neutral saturation
            np.exp(-0.5 * ((L - 125.0) / 45.0) ** 2) *
            (0.35 + 0.65 * np.clip(anisotropy_smooth * 2.5, 0.0, 1.0))    # Directional wood grain
        )

        # Indoor Class 16: Vinyl / Linoleum
        # Resilient synthetic sheet: uniform light/pastel color, soft matte-to-satin, seamless
        score_vinyl = (
            0.80 * np.exp(-0.5 * ((L - 165.0) / 40.0) ** 2) *
            np.exp(-0.5 * (texture_smooth / 4.5) ** 2) *
            np.exp(-0.5 * (granite_speckle / 5.5) ** 2) *
            (1.0 - 0.80 * tile_grid_score) *
            (1.0 - np.clip(glare_density * 5.0, 0.0, 1.0)) *
            (1.0 - np.clip(anisotropy_smooth * 2.0, 0.0, 1.0))
        )

        # Indoor Class 17: Rubber Floor
        # Gym/corridor high-traction rubber: dark or saturated matte, zero specular glare
        score_rubber = (
            np.exp(-0.5 * ((L - 60.0) / 28.0) ** 2) *
            np.exp(-0.5 * (S / 35.0) ** 2) *
            np.exp(-0.5 * (texture_smooth / 10.0) ** 2) *
            (1.0 - np.clip(glare_density * 20.0, 0.0, 1.0)) *             # Highly absorptive
            np.exp(-0.5 * (granite_speckle / 9.0) ** 2)
        )

        # Indoor Class 18: Indoor Mat
        # Localized floor runner / entrance mat: textured woven ribbing, bounded contrast
        score_indoor_mat = (
            np.exp(-0.5 * ((L - 90.0) / 40.0) ** 2) *
            (1.0 - np.exp(-0.5 * (texture_smooth / 6.0) ** 2)) *          # Woven surface roughness
            np.exp(-0.5 * ((texture_smooth - 12.0) / 10.0) ** 2) *
            (1.0 - np.clip(glare_density * 15.0, 0.0, 1.0))
        )

        # ---------------- 9. Stack Scores for All 18 Terrain Classes ----------------
        scores = np.stack([
            score_concrete_outdoor,   # 0 -> class 1
            score_asphalt,            # 1 -> class 2
            score_grass,              # 2 -> class 3
            score_gravel,             # 3 -> class 4
            score_sand,               # 4 -> class 5
            score_soil,               # 5 -> class 6
            score_mud,                # 6 -> class 7
            score_wet,                # 7 -> class 8
            score_tile,               # 8 -> class 9 (Tile Ceramic/Vitrified)
            score_carpet,             # 9 -> class 10 (Carpet)
            score_marble,             # 10 -> class 11 (Marble)
            score_granite,            # 11 -> class 12 (Granite)
            score_polished_stone,     # 12 -> class 13 (Polished Stone)
            score_concrete_floor,     # 13 -> class 14 (Concrete Floor Indoor)
            score_wood_laminate,      # 14 -> class 15 (Wood / Laminate Floor)
            score_vinyl,              # 15 -> class 16 (Vinyl / Linoleum)
            score_rubber,             # 16 -> class 17 (Rubber Floor)
            score_indoor_mat,         # 17 -> class 18 (Indoor Mat)
        ], axis=0)

        # Compute maximum class index and confidence
        best_class_idx = np.argmax(scores, axis=0)
        best_score = np.max(scores, axis=0)

        # Map to 1-based class IDs (0 is reserved for unknown)
        assigned_class = best_class_idx + 1

        # Apply confidence threshold gating: low confidence is strictly gated to 0 (unknown)
        valid_pred = (best_score >= self.conf_thresh)
        output_mask[valid_pred] = assigned_class[valid_pred]
        output_conf[valid_pred] = best_score[valid_pred]

        # Unknown pixels retain class 0 and low confidence
        output_mask[~valid_pred] = 0
        output_conf[~valid_pred] = np.clip(best_score[~valid_pred], 0.0, self.conf_thresh)

        return output_mask, output_conf

    def _classify_ground(self, image_bgr: np.ndarray, ground_roi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Backward-compatible full-frame classification method."""
        h, w = image_bgr.shape[:2]
        output_mask = np.zeros((h, w), dtype=np.uint8)
        output_conf = np.zeros((h, w), dtype=np.float32)

        ys, xs = np.where(ground_roi)
        if len(ys) == 0 or len(xs) == 0:
            return output_mask, output_conf

        y1, y2 = int(np.min(ys)), int(np.max(ys)) + 1
        x1, x2 = int(np.min(xs)), int(np.max(xs)) + 1

        roi_bgr = image_bgr[y1:y2, x1:x2]
        roi_mask, roi_conf = self._classify_roi(roi_bgr)

        output_mask[y1:y2, x1:x2] = roi_mask
        output_conf[y1:y2, x1:x2] = roi_conf
        return output_mask, output_conf

    def create_overlay(self, image_bgr: np.ndarray, result: TerrainResult, alpha: float = 0.42) -> np.ndarray:
        """Generate a semi-transparent colorized segmentation overlay on the RGB frame."""
        h, w = image_bgr.shape[:2]
        color_mask = np.zeros_like(image_bgr)

        # Colorize ground ROI pixels based on assigned class
        for cid, color in self.class_colors.items():
            pixel_match = (result.mask == cid) & result.ground_roi_mask
            if np.any(pixel_match):
                color_mask[pixel_match] = color

        # Alpha blend over ground ROI
        overlay = image_bgr.copy()
        ground_pixels = result.ground_roi_mask
        overlay[ground_pixels] = cv2.addWeighted(
            image_bgr[ground_pixels], 1.0 - alpha,
            color_mask[ground_pixels], alpha,
            0.0
        )

        # Draw subtle ROI boundary line
        roi_top_y = int(self.roi_top * h)
        cv2.line(overlay, (0, roi_top_y), (w, roi_top_y), (0, 255, 255), 1, cv2.LINE_AA)

        # HUD Annotation on Overlay
        dom_display = get_display_name(result.dominant_terrain)
        domain_tag = f"[{result.dominant_domain}]"
        hud_text = f"TERRAIN: {domain_tag} {dom_display.upper()} ({result.dominant_proportion:.0%}) | CONF: {result.mean_confidence:.2f}"
        cv2.putText(
            overlay,
            hud_text,
            (10, max(20, roi_top_y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

        return overlay
