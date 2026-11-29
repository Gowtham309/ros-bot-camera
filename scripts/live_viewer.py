"""
Interactive RealSense RGB-D Live Viewer and Health Monitor.

Features:
- Side-by-side synchronized RGB and depth colormap streaming.
- Dynamic health and performance HUD overlay (FPS, frame delay, valid depth ratio, health status).
- Interactive mouse probe: click/move to measure exact metric distance (meters) and 3D point (X, Y, Z).
- Press 's' to take a synchronized RGB-D snapshot.
- Press 'f' to toggle post-processing depth filters.
- Press 'q' or 'ESC' to exit.
"""

import os
import sys
import time
import argparse
import logging
import yaml
import numpy as np
import cv2

# Ensure project root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from rover_vision.camera.realsense_camera import RealSenseCamera

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("live_viewer")


# Global mouse probe coordinates
mouse_x, mouse_y = 320, 240


def on_mouse(event, x, y, flags, param):
    global mouse_x, mouse_y
    if event == cv2.EVENT_MOUSEMOVE or event == cv2.EVENT_LBUTTONDOWN:
        # If display is side-by-side (width = 1280), map right image back to 640
        if x >= 640:
            mouse_x = x - 640
        else:
            mouse_x = x
        mouse_y = y


def main():
    parser = argparse.ArgumentParser(description="RealSense RGB-D Live Viewer")
    parser.add_argument("--config", type=str, default="config/camera.yaml", help="Camera config YAML")
    parser.add_argument("--snapshot-dir", type=str, default="data/snapshots", help="Directory to save snapshots")
    args = parser.parse_args()

    os.makedirs(args.snapshot_dir, exist_ok=True)

    config_path = os.path.abspath(args.config)
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    camera = RealSenseCamera(config)
    logger.info("Starting RealSense camera...")
    if not camera.start():
        logger.error(f"Failed to start camera: {camera.health.last_error_msg}")
        return 1

    window_name = "Rover Perception - Intel RealSense D435i Live Monitor"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, on_mouse)

    apply_filters = True
    snapshot_count = 0

    try:
        while True:
            frame_data = camera.capture_frame(timeout_ms=2000, apply_filters=apply_filters, generate_colormap=True)
            if frame_data is None:
                logger.warning("Frame timeout, attempting to continue...")
                continue

            color_bgr = frame_data.color_image.copy()
            depth_meters = frame_data.depth_image_meters
            depth_color = frame_data.depth_colormap if frame_data.depth_colormap is not None else np.zeros_like(color_bgr)

            h, w = depth_meters.shape
            cur_x = int(np.clip(mouse_x, 0, w - 1))
            cur_y = int(np.clip(mouse_y, 0, h - 1))

            # Query probed distance and 3D coordinates
            probe_dist = float(depth_meters[cur_y, cur_x])
            pt_3d = camera.deproject_pixel_to_point(cur_x, cur_y, probe_dist)

            # Draw crosshair on RGB
            cv2.drawMarker(color_bgr, (cur_x, cur_y), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
            cv2.drawMarker(depth_color, (cur_x, cur_y), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)

            # Combine Side-by-Side (RGB on Left, Depth Colormap on Right)
            combined = np.hstack((color_bgr, depth_color))

            # Render HUD Overlay Banner
            hud_color = (0, 200, 0) if camera.health.is_healthy else (0, 0, 220)
            status_text = "HEALTHY" if camera.health.is_healthy else "UNHEALTHY"

            # Top bar overlay
            cv2.rectangle(combined, (0, 0), (combined.shape[1], 45), (30, 30, 30), -1)
            cv2.putText(
                combined,
                f"DEVICE: {camera.health.device_name} (S/N: {camera.health.serial_number}) | "
                f"FPS: {camera.health.fps_actual:.1f} | LATENCY: {camera.health.frame_delay_ms:.1f}ms | "
                f"VALID DEPTH: {camera.health.valid_depth_ratio:.1%} | STATUS: {status_text}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                hud_color,
                2,
                cv2.LINE_AA,
            )

            # Bottom info bar for mouse probe
            cv2.rectangle(combined, (0, combined.shape[0] - 35), (combined.shape[1], combined.shape[0]), (20, 20, 20), -1)
            if pt_3d is not None and probe_dist > 0.05:
                probe_text = (
                    f"PROBE @ [{cur_x}, {cur_y}]: Distance = {probe_dist:.3f} m | "
                    f"3D Optical = [X: {pt_3d[0]:+.3f}m, Y: {pt_3d[1]:+.3f}m, Z: {pt_3d[2]:+.3f}m] | "
                    f"Filters: {'ON' if apply_filters else 'OFF'} ('f' to toggle) | 's' = Snapshot | 'q' = Exit"
                )
            else:
                probe_text = (
                    f"PROBE @ [{cur_x}, {cur_y}]: Distance = INVALID / OUT OF RANGE | "
                    f"Filters: {'ON' if apply_filters else 'OFF'} | 's' = Snapshot | 'q' = Exit"
                )
            cv2.putText(
                combined,
                probe_text,
                (12, combined.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, combined)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:
                logger.info("Exiting viewer.")
                break
            elif key == ord('s'):
                snapshot_count += 1
                t_str = time.strftime("%Y%m%d_%H%M%S")
                rgb_out = os.path.join(args.snapshot_dir, f"snap_{t_str}_{snapshot_count:03d}_rgb.png")
                depth_out = os.path.join(args.snapshot_dir, f"snap_{t_str}_{snapshot_count:03d}_depth.png")
                cv2.imwrite(rgb_out, frame_data.color_image)
                cv2.imwrite(depth_out, frame_data.depth_image_raw)
                logger.info(f"Saved snapshot #{snapshot_count}: {rgb_out} and {depth_out}")
            elif key == ord('f'):
                apply_filters = not apply_filters
                logger.info(f"Post-processing filters set to: {apply_filters}")

    finally:
        camera.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())

