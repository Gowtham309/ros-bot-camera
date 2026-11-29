"""
Unified Perception Dashboard for Autonomous Rover.

Displays:
1. RGB stream with 3D Object Detection bounding boxes and distance tags.
2. Aligned Depth colormap with interactive crosshair probe.
3. Terrain semantic segmentation mask overlay with ground ROI boundary.
4. Real-time Telemetry HUD (object list, terrain distribution bars, sensor health).
"""

import time
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import cv2

from ..camera.realsense_camera import CameraHealth, CameraIntrinsics
from ..detection.object_detector import Detection
from ..segmentation.terrain_segmenter import TerrainResult, TERRAIN_CLASSES, get_display_name, is_indoor


class PerceptionDashboard:
    """
    Unified multi-stream perception dashboard for differential-drive rovers.
    Composes a single research-grade graphical interface.
    """

    def __init__(self, width: int = 1440, height: int = 860):
        self.width = width
        self.height = height

        # Sub-panel dimensions
        self.panel_w = 480
        self.panel_h = 360
        self.side_w = 480
        self.side_h = 740

        # Visualization modes
        self.show_terrain_overlay = True
        self.show_depth_sample_boxes = True
        self.mouse_x = 320
        self.mouse_y = 240

    def set_mouse_probe(self, x: int, y: int):
        """Update interactive probe coordinate mapped from dashboard space to camera space."""
        # Check if cursor is inside Top-Left panel (RGB) [20:500, 55:415]
        if 20 <= x < 20 + self.panel_w and 55 <= y < 55 + self.panel_h:
            self.mouse_x = int((x - 20) * (640 / self.panel_w))
            self.mouse_y = int((y - 55) * (480 / self.panel_h))
        # Or Top-Right panel (Depth) [510:990, 55:415]
        elif 510 <= x < 510 + self.panel_w and 55 <= y < 55 + self.panel_h:
            self.mouse_x = int((x - 510) * (640 / self.panel_w))
            self.mouse_y = int((y - 55) * (480 / self.panel_h))

    def render(
        self,
        color_image: np.ndarray,
        depth_colormap: np.ndarray,
        depth_meters: np.ndarray,
        detections: List[Detection],
        terrain_result: Optional[TerrainResult],
        health: CameraHealth,
        intrinsics: Optional[CameraIntrinsics],
        latency_breakdown: Dict[str, float],
    ) -> np.ndarray:
        """
        Compose all sensor streams and perception telemetry into a single unified window.
        """
        # Create base canvas with dark metallic background
        canvas = np.full((self.height, self.width, 3), 20, dtype=np.uint8)

        # 1. Top Global Navigation & Health Banner
        self._render_top_banner(canvas, health, latency_breakdown)

        # 2. Panel 1: RGB Detection View (Top-Left)
        rgb_vis = self._render_detection_panel(color_image, detections)
        rgb_resized = cv2.resize(rgb_vis, (self.panel_w, self.panel_h))
        self._embed_panel(canvas, rgb_resized, x=20, y=55, title="1. RGB CAMERA & 3D OBJECT DETECTION")

        # 3. Panel 2: Aligned Depth Stream (Top-Middle)
        depth_vis = self._render_depth_panel(depth_colormap, depth_meters, intrinsics)
        depth_resized = cv2.resize(depth_vis, (self.panel_w, self.panel_h))
        self._embed_panel(canvas, depth_resized, x=510, y=55, title="2. ALIGNED METRIC DEPTH & 3D PROBE")

        # 4. Panel 3: Terrain Semantic Segmentation (Bottom-Left)
        terrain_vis = self._render_terrain_panel(color_image, terrain_result)
        terrain_resized = cv2.resize(terrain_vis, (self.panel_w * 2 + 10, self.panel_h))
        self._embed_panel(canvas, terrain_resized, x=20, y=440, title="3. TERRAIN CLASSIFICATION & GROUND SEMANTIC ROI")

        # 5. Panel 4: Perception Telemetry & Status HUD (Right Side)
        self._render_telemetry_sidebar(canvas, detections, terrain_result, health, x=1000, y=55, w=420, h=745)

        # 6. Bottom Status & Shortcut Bar
        self._render_bottom_bar(canvas, depth_meters, intrinsics)

        return canvas

    def _embed_panel(self, canvas: np.ndarray, panel_img: np.ndarray, x: int, y: int, title: str):
        """Draw a decorated panel frame with title badge."""
        ph, pw = panel_img.shape[:2]
        # Draw frame outline
        cv2.rectangle(canvas, (x - 2, y - 2), (x + pw + 2, y + ph + 2), (55, 55, 55), 1)
        # Title banner
        cv2.rectangle(canvas, (x - 2, y - 24), (x + pw + 2, y - 2), (35, 35, 35), -1)
        cv2.putText(canvas, title, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 200), 1, cv2.LINE_AA)
        # Place image
        canvas[y:y + ph, x:x + pw] = panel_img

    def _render_top_banner(self, canvas: np.ndarray, health: CameraHealth, latencies: Dict[str, float]):
        """Top executive summary banner."""
        cv2.rectangle(canvas, (0, 0), (self.width, 42), (28, 28, 28), -1)
        cv2.line(canvas, (0, 42), (self.width, 42), (60, 60, 60), 1)

        # Status Badge
        status_color = (0, 220, 0) if health.is_healthy else (0, 0, 220)
        status_text = "SYSTEM HEALTHY" if health.is_healthy else "SENSOR ALERT"
        cv2.rectangle(canvas, (14, 8), (145, 34), (45, 45, 45), -1)
        cv2.rectangle(canvas, (14, 8), (145, 34), status_color, 1)
        cv2.putText(canvas, status_text, (22, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.42, status_color, 1, cv2.LINE_AA)

        # Telemetry metrics
        total_lat = sum(latencies.values())
        sys_fps = 1000.0 / total_lat if total_lat > 0 else health.fps_actual

        metrics_text = (
            f"DEVICE: {health.device_name} (S/N: {health.serial_number}, USB: {health.usb_type_descriptor})  |  "
            f"SENSOR FPS: {health.fps_actual:.1f}  |  PIPELINE FPS: {sys_fps:.1f}  |  "
            f"TOTAL LATENCY: {total_lat:.1f}ms (Det: {latencies.get('detection', 0.0):.1f}ms, Seg: {latencies.get('segmentation', 0.0):.1f}ms)  |  "
            f"VALID DEPTH: {health.valid_depth_ratio:.1%}"
        )
        cv2.putText(canvas, metrics_text, (160, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 230, 230), 1, cv2.LINE_AA)

    def _render_detection_panel(self, color_image: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """Render detection boxes, bottom-center ground contact points, and 3D distance tags."""
        vis = color_image.copy()

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = (0, 220, 0) if det.is_distance_valid else (0, 140, 255)

            # Box
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            # Bottom center marker (ground contact)
            u_bc, v_bc = int(det.bottom_center[0]), int(det.bottom_center[1])
            cv2.circle(vis, (u_bc, v_bc), 5, (0, 255, 255), -1)

            # Depth sampling box
            if self.show_depth_sample_boxes and det.depth_sample_box:
                sx1, sy1, sx2, sy2 = det.depth_sample_box
                cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), (255, 220, 0), 1, cv2.LINE_AA)

            # Tag label
            if det.is_distance_valid and det.distance_m is not None:
                tag = f"{det.class_name.upper()} {det.confidence:.2f} | {det.distance_m:.2f}m"
            else:
                tag = f"{det.class_name.upper()} {det.confidence:.2f} | Dist: N/A"

            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(vis, (x1, max(0, y1 - 20)), (x1 + tw + 6, max(0, y1)), (25, 25, 25), -1)
            cv2.putText(vis, tag, (x1 + 3, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        # Crosshair probe indicator
        cv2.drawMarker(vis, (self.mouse_x, self.mouse_y), (0, 255, 255), cv2.MARKER_CROSS, 14, 1)
        return vis

    def _render_depth_panel(
        self,
        depth_colormap: Optional[np.ndarray],
        depth_meters: np.ndarray,
        intrinsics: Optional[CameraIntrinsics],
    ) -> np.ndarray:
        """Render colorized depth with crosshair probe."""
        if depth_colormap is not None:
            vis = depth_colormap.copy()
        else:
            # Fallback turbo colormap
            norm = np.clip(depth_meters / 5.0 * 255.0, 0, 255).astype(np.uint8)
            vis = cv2.applyColorMap(255 - norm, cv2.COLORMAP_TURBO)
            vis[depth_meters <= 0.05] = 0

        # Draw crosshair at probe location
        cv2.drawMarker(vis, (self.mouse_x, self.mouse_y), (0, 255, 255), cv2.MARKER_CROSS, 14, 1)

        # Distance text near probe
        d_val = float(depth_meters[self.mouse_y, self.mouse_x])
        if d_val > 0.05:
            cv2.putText(vis, f"{d_val:.2f}m", (self.mouse_x + 10, self.mouse_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        return vis

    def _render_terrain_panel(self, color_image: np.ndarray, result: Optional[TerrainResult]) -> np.ndarray:
        """Render terrain segmentation overlay with ground ROI horizon."""
        if result is None:
            return color_image.copy()

        h, w = color_image.shape[:2]
        color_mask = np.zeros_like(color_image)

        # Map class colors
        from ..segmentation.terrain_segmenter import DEFAULT_CLASS_COLORS
        for cid, color in DEFAULT_CLASS_COLORS.items():
            match = (result.mask == cid) & result.ground_roi_mask
            if np.any(match):
                color_mask[match] = color

        # Alpha blend
        vis = color_image.copy()
        ground = result.ground_roi_mask
        vis[ground] = cv2.addWeighted(color_image[ground], 0.55, color_mask[ground], 0.45, 0.0)

        # Draw Horizon Line
        roi_top_y = int(np.where(ground)[0].min()) if np.any(ground) else int(h * 0.45)
        cv2.line(vis, (0, roi_top_y), (w, roi_top_y), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, "GROUND ROI HORIZON", (12, roi_top_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)

        return vis

    def _render_telemetry_sidebar(
        self,
        canvas: np.ndarray,
        detections: List[Detection],
        terrain_result: Optional[TerrainResult],
        health: CameraHealth,
        x: int,
        y: int,
        w: int,
        h: int,
    ):
        """Render the structured right-hand perception telemetry panel."""
        # Frame
        cv2.rectangle(canvas, (x - 2, y - 24), (x + w, y + h), (35, 35, 35), -1)
        cv2.rectangle(canvas, (x - 2, y - 24), (x + w, y + h), (60, 60, 60), 1)

        # Section 1: Detected Obstacles (Top Half of Sidebar)
        cv2.putText(canvas, "DETECTED OBSTACLES & 3D POSITIONS", (x + 10, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 200), 1, cv2.LINE_AA)

        valid_count = sum(1 for d in detections if d.is_distance_valid)
        cv2.putText(canvas, f"Total Objects: {len(detections)}  (Valid 3D: {valid_count})", (x + 12, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.line(canvas, (x + 12, y + 26), (x + w - 12, y + 26), (70, 70, 70), 1)

        cur_y = y + 46
        if len(detections) == 0:
            cv2.putText(canvas, "No obstacles detected in FOV", (x + 16, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (130, 130, 130), 1, cv2.LINE_AA)
            cur_y += 30
        else:
            # Display up to 5 detections
            for idx, det in enumerate(detections[:5], 1):
                badge_color = (0, 220, 0) if det.is_distance_valid else (0, 140, 255)
                # Obstacle header
                obj_line = f"[{idx}] {det.class_name.upper()}  (conf: {det.confidence:.2f})"
                cv2.putText(canvas, obj_line, (x + 14, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
                cur_y += 18

                # Distance & 3D Coordinates
                if det.is_distance_valid and det.distance_m is not None:
                    pos_str = f"X:{det.point_3d[0]:+.2f}m, Y:{det.point_3d[1]:+.2f}m, Z:{det.point_3d[2]:.2f}m" if det.point_3d is not None else ""
                    dist_line = f"    Dist: {det.distance_m:.2f}m  |  3D: [{pos_str}]"
                    cv2.putText(canvas, dist_line, (x + 14, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, badge_color, 1, cv2.LINE_AA)
                else:
                    dist_line = f"    Dist: UNRELIABLE ({det.rejection_reason})"
                    cv2.putText(canvas, dist_line, (x + 14, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 140, 255), 1, cv2.LINE_AA)
                cur_y += 26

        # Section 2: Terrain Distribution Breakdown
        cur_y = max(cur_y + 10, y + 250)
        cv2.line(canvas, (x + 12, cur_y), (x + w - 12, cur_y), (70, 70, 70), 1)
        cur_y += 20
        cv2.putText(canvas, "TERRAIN SEMANTIC BREAKDOWN", (x + 10, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 200), 1, cv2.LINE_AA)
        cur_y += 22

        if terrain_result is not None:
            dom_name = get_display_name(terrain_result.dominant_terrain)
            dom_text = f"Dominant: [{terrain_result.dominant_domain}] {dom_name.upper()} ({terrain_result.dominant_proportion:.1%})"
            cv2.putText(canvas, dom_text, (x + 12, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)
            cur_y += 20

            # Show Top 3 Predicted Categories
            top_str = "Top 3: " + ", ".join([f"{get_display_name(c)} ({p:.0%})" for c, p, _ in terrain_result.top_predictions[:3]])
            cv2.putText(canvas, top_str, (x + 12, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 240, 255), 1, cv2.LINE_AA)
            cur_y += 24

            from ..segmentation.terrain_segmenter import DEFAULT_CLASS_COLORS
            # Sort top classes by area proportion
            sorted_terrain = sorted(terrain_result.class_proportions.items(), key=lambda t: t[1], reverse=True)
            bar_max_w = w - 195

            for cname, prop in sorted_terrain[:7]:
                if prop < 0.01:
                    continue
                cid = next((k for k, v in TERRAIN_CLASSES.items() if v == cname), 0)
                color = DEFAULT_CLASS_COLORS.get(cid, (128, 128, 128))

                # Color block
                cv2.rectangle(canvas, (x + 14, cur_y - 11), (x + 28, cur_y + 4), color, -1)
                cv2.rectangle(canvas, (x + 14, cur_y - 11), (x + 28, cur_y + 4), (180, 180, 180), 1)

                # Name and percentage
                short_name = get_display_name(cname)[:14]
                cv2.putText(canvas, f"{short_name:14s}", (x + 34, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 220), 1, cv2.LINE_AA)
                cv2.putText(canvas, f"{prop:5.1%}", (x + 130, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 255, 180), 1, cv2.LINE_AA)

                # Proportion bar
                bar_len = int(bar_max_w * prop)
                if bar_len > 0:
                    cv2.rectangle(canvas, (x + 180, cur_y - 9), (x + 180 + bar_len, cur_y + 3), color, -1)
                cv2.rectangle(canvas, (x + 180, cur_y - 9), (x + 180 + bar_max_w, cur_y + 3), (60, 60, 60), 1)
                cur_y += 20

        # Section 3: Sensor & Hardware Health
        cur_y = y + h - 130
        cv2.line(canvas, (x + 12, cur_y), (x + w - 12, cur_y), (70, 70, 70), 1)
        cur_y += 20
        cv2.putText(canvas, "SENSOR HEALTH & STREAM TIMING", (x + 10, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 200), 1, cv2.LINE_AA)
        cur_y += 22
        cv2.putText(canvas, f"Frame Latency:  {health.frame_delay_ms:.1f} ms", (x + 14, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
        cur_y += 18
        cv2.putText(canvas, f"Dropped Frames: {health.consecutive_dropped_frames}", (x + 14, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
        cur_y += 18
        cv2.putText(canvas, f"Valid Depth:    {health.valid_depth_ratio:.1%}", (x + 14, cur_y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)

    def _render_bottom_bar(self, canvas: np.ndarray, depth_meters: np.ndarray, intrinsics: Optional[CameraIntrinsics]):
        """Bottom interactive probe readout and hotkey guide."""
        cv2.rectangle(canvas, (0, self.height - 40), (self.width, self.height), (28, 28, 28), -1)
        cv2.line(canvas, (0, self.height - 40), (self.width, self.height - 40), (60, 60, 60), 1)

        # Query distance and 3D position at current probed pixel
        h_d, w_d = depth_meters.shape
        px = int(np.clip(self.mouse_x, 0, w_d - 1))
        py = int(np.clip(self.mouse_y, 0, h_d - 1))
        p_dist = float(depth_meters[py, px])

        if p_dist > 0.05 and intrinsics:
            x_3d = (px - intrinsics.ppx) * p_dist / intrinsics.fx
            y_3d = (py - intrinsics.ppy) * p_dist / intrinsics.fy
            probe_str = f"INTERACTIVE PROBE @ ({px}, {py}):  Metric Depth Z = {p_dist:.3f} m  |  3D Optical = [X: {x_3d:+.3f}m, Y: {y_3d:+.3f}m, Z: {p_dist:.3f}m]"
        else:
            probe_str = f"INTERACTIVE PROBE @ ({px}, {py}):  Metric Depth = INVALID / OUT OF RANGE"

        cv2.putText(canvas, probe_str, (16, self.height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 255), 1, cv2.LINE_AA)

        shortcut_str = "SHORTCUTS:  [s] Save Synchronized Snapshot  |  [q / ESC] Exit"
        cv2.putText(canvas, shortcut_str, (self.width - 480, self.height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)

