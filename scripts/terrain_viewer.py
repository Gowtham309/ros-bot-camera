"""
Interactive Real-Time Terrain Classification & Semantic Ground Viewer.

Features:
- Live streaming from Intel RealSense D435i.
- Real-time ground ROI semantic segmentation into 8 terrain classes + Unknown.
- Semi-transparent color-coded mask overlay with adjustable alpha blending.
- Live HUD displaying dominant terrain, class breakdown distribution, and confidence.
- Press 's' to save annotated snapshot and JSON terrain distribution metadata.
- Press 't' to cycle overlay opacity (0%, 45%, 75%).
- Press 'q' or 'ESC' to exit.
"""

import os
import sys
import time
import json
import argparse
import logging
import yaml
import numpy as np
import cv2

# Ensure project root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from rover_vision.camera.realsense_camera import RealSenseCamera
from rover_vision.segmentation.terrain_segmenter import (
    TerrainSegmenter,
    TERRAIN_CLASSES,
    get_display_name,
    is_indoor,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("terrain_viewer")


def draw_terrain_legend(canvas: np.ndarray, result, segmenter: TerrainSegmenter):
    """Draw a graphical legend and distribution bar chart on the side pane."""
    h, w = canvas.shape[:2]
    # Draw dark panel background
    cv2.rectangle(canvas, (0, 0), (w, h), (24, 24, 24), -1)

    # Title
    cv2.putText(canvas, "TERRAIN CLASSIFICATION", (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
    dom_title = get_display_name(result.dominant_terrain)
    cv2.putText(canvas, f"Dominant: [{result.dominant_domain}] {dom_title}", (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 220), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Coverage: {result.dominant_proportion:.1%} | Conf: {result.mean_confidence:.2f}", (14, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)

    # Top 3 summary line
    top3_txt = "Top 3: " + ", ".join([f"{get_display_name(c)[:10]} ({p:.0%})" for c, p, _ in result.top_predictions[:3]])
    cv2.putText(canvas, top3_txt, (14, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 240, 255), 1, cv2.LINE_AA)

    # Divider line
    cv2.line(canvas, (14, 98), (w - 14, 98), (70, 70, 70), 1)

    # Class Breakdown Bars
    y_start = 120
    bar_max_w = w - 190

    # Sort classes by proportion
    sorted_classes = sorted(result.class_proportions.items(), key=lambda x: x[1], reverse=True)

    for idx, (cname, prop) in enumerate(sorted_classes[:10]):
        # Find class ID
        cid = next((k for k, v in TERRAIN_CLASSES.items() if v == cname), 0)
        color = segmenter.class_colors.get(cid, (128, 128, 128))

        y = y_start + idx * 30

        # Class color badge
        cv2.rectangle(canvas, (14, y - 10), (28, y + 4), color, -1)
        cv2.rectangle(canvas, (14, y - 10), (28, y + 4), (200, 200, 200), 1)

        # Domain badge
        d_tag = "IN" if is_indoor(cname) else ("?" if cname == "unknown" else "OUT")
        cv2.putText(canvas, d_tag, (34, y), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0, 220, 255), 1, cv2.LINE_AA)

        # Class name & percentage
        disp_name = get_display_name(cname)[:14]
        cv2.putText(canvas, f"{disp_name:14s}", (58, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{prop:5.1%}", (145, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 255, 180), 1, cv2.LINE_AA)

        # Proportion bar
        bar_len = int(bar_max_w * prop)
        if bar_len > 0:
            cv2.rectangle(canvas, (195, y - 8), (195 + bar_len, y + 3), color, -1)
        cv2.rectangle(canvas, (195, y - 8), (195 + bar_max_w, y + 3), (60, 60, 60), 1)


def main():
    parser = argparse.ArgumentParser(description="Real-Time Terrain Segmentation Viewer")
    parser.add_argument("--camera-config", type=str, default="config/camera.yaml", help="Path to camera config")
    parser.add_argument("--segmentation-config", type=str, default="config/segmentation.yaml", help="Path to segmentation config")
    parser.add_argument("--snapshot-dir", type=str, default="data/terrain", help="Output directory for snapshots")
    args = parser.parse_args()

    os.makedirs(args.snapshot_dir, exist_ok=True)

    # 1. Load Configurations
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    with open(os.path.join(root_dir, args.camera_config), "r") as f:
        cam_cfg = yaml.safe_load(f)
    with open(os.path.join(root_dir, args.segmentation_config), "r") as f:
        seg_cfg = yaml.safe_load(f)

    # 2. Initialize Camera and Segmenter
    camera = RealSenseCamera(cam_cfg)
    logger.info("Connecting to RealSense camera...")
    if not camera.start():
        logger.error(f"Failed to start camera: {camera.health.last_error_msg}")
        return 1

    segmenter = TerrainSegmenter(seg_cfg)
    logger.info("Terrain Segmenter initialized.")

    window_name = "Rover Perception - Terrain Semantic Segmentation Monitor"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    alpha_levels = [0.45, 0.70, 0.0]
    alpha_idx = 0
    snapshot_counter = 0

    try:
        while True:
            frame_data = camera.capture_frame(timeout_ms=2000, apply_filters=True)
            if frame_data is None:
                continue

            # Run Terrain Segmentation
            t_start = time.time()
            result = segmenter.segment(frame_data.color_image, frame_data.depth_image_meters)
            seg_time_ms = (time.time() - t_start) * 1000.0

            # Render Overlay on Camera Feed
            cur_alpha = alpha_levels[alpha_idx]
            overlay = segmenter.create_overlay(frame_data.color_image, result, alpha=cur_alpha)

            # Create Side HUD Legend Pane (320px wide)
            h, w = overlay.shape[:2]
            legend_pane = np.zeros((h, 340, 3), dtype=np.uint8)
            draw_terrain_legend(legend_pane, result, segmenter)

            # Combine Side-by-Side: Overlay (640x480) + Legend (340x480)
            combined = np.hstack((overlay, legend_pane))

            # Top HUD Status Bar
            cv2.rectangle(combined, (0, 0), (combined.shape[1], 36), (25, 25, 25), -1)
            hud_text = (
                f"TERRAIN: {result.dominant_terrain.upper()} ({result.dominant_proportion:.1%}) | "
                f"LATENCY: {seg_time_ms:.1f}ms | FPS: {camera.health.fps_actual:.1f} | "
                f"ALPHA: {int(cur_alpha*100)}% ('t' to toggle) | 's': Save | 'q': Exit"
            )
            cv2.putText(
                combined,
                hud_text,
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 180),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, combined)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:
                logger.info("Exiting viewer.")
                break
            elif key == ord('t'):
                alpha_idx = (alpha_idx + 1) % len(alpha_levels)
                logger.info(f"Overlay opacity set to: {int(alpha_levels[alpha_idx]*100)}%")
            elif key == ord('s'):
                snapshot_counter += 1
                t_str = time.strftime("%Y%m%d_%H%M%S")
                rgb_path = os.path.join(args.snapshot_dir, f"terrain_{t_str}_{snapshot_counter:03d}_rgb.png")
                overlay_path = os.path.join(args.snapshot_dir, f"terrain_{t_str}_{snapshot_counter:03d}_overlay.png")
                mask_path = os.path.join(args.snapshot_dir, f"terrain_{t_str}_{snapshot_counter:03d}_mask.png")
                json_path = os.path.join(args.snapshot_dir, f"terrain_{t_str}_{snapshot_counter:03d}.json")

                cv2.imwrite(rgb_path, frame_data.color_image)
                cv2.imwrite(overlay_path, overlay)
                cv2.imwrite(mask_path, result.mask)
                with open(json_path, "w") as f:
                    json.dump(result.to_dict(), f, indent=2)
                logger.info(f"Saved terrain snapshot #{snapshot_counter} to {args.snapshot_dir}")

    finally:
        camera.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())

