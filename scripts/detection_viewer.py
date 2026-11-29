"""
Interactive Real-Time Object Detection & 3D Spatial Perception Viewer.

Features:
- Live streaming from Intel RealSense D435i.
- Real-time YOLOv5n inference on RGB feed.
- Lower-central bounding-box depth sampling with outlier rejection.
- 3D spatial position calculation [X, Y, Z] relative to camera optical axis.
- Visual status HUD showing detection count, inference latency, and camera health.
- Press 's' to save an annotated snapshot and structured JSON detection metadata.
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
from rover_vision.detection.object_detector import ObjectDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("detection_viewer")


def main():
    parser = argparse.ArgumentParser(description="Real-Time Object Detection & 3D Spatial Viewer")
    parser.add_argument("--camera-config", type=str, default="config/camera.yaml", help="Path to camera config")
    parser.add_argument("--detection-config", type=str, default="config/detection.yaml", help="Path to detection config")
    parser.add_argument("--snapshot-dir", type=str, default="data/detections", help="Output directory for snapshots")
    args = parser.parse_args()

    os.makedirs(args.snapshot_dir, exist_ok=True)

    # 1. Load Configurations
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    with open(os.path.join(root_dir, args.camera_config), "r") as f:
        cam_cfg = yaml.safe_load(f)
    with open(os.path.join(root_dir, args.detection_config), "r") as f:
        det_cfg = yaml.safe_load(f)

    # 2. Initialize Camera and Detector
    camera = RealSenseCamera(cam_cfg)
    logger.info("Connecting to RealSense camera...")
    if not camera.start():
        logger.error(f"Failed to start camera: {camera.health.last_error_msg}")
        return 1

    detector = ObjectDetector(det_cfg)
    logger.info("Object Detector initialized successfully.")

    window_name = "Rover Perception - Real-Time 3D Object Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    snapshot_counter = 0

    try:
        while True:
            frame_data = camera.capture_frame(timeout_ms=2000, apply_filters=True)
            if frame_data is None:
                continue

            t_start = time.time()
            detections = detector.detect(
                frame_data.color_image,
                depth_meters=frame_data.depth_image_meters,
                intrinsics=frame_data.color_intrinsics,
            )
            inf_time_ms = (time.time() - t_start) * 1000.0

            # Render detections
            annotated = detector.draw_detections(frame_data.color_image, detections)

            # Draw HUD Banner
            h, w = annotated.shape[:2]
            cv2.rectangle(annotated, (0, 0), (w, 42), (25, 25, 25), -1)

            valid_count = sum(1 for d in detections if d.is_distance_valid)
            hud_text = (
                f"OBJECTS: {len(detections)} (Valid 3D: {valid_count}) | "
                f"INFERENCE: {inf_time_ms:.1f}ms | CAMERA FPS: {camera.health.fps_actual:.1f} | "
                f"HEALTH: {'OK' if camera.health.is_healthy else 'WARN'} | 's': Save | 'q': Exit"
            )
            cv2.putText(
                annotated,
                hud_text,
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 255, 180),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, annotated)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:
                logger.info("Exiting viewer.")
                break
            elif key == ord('s'):
                snapshot_counter += 1
                t_str = time.strftime("%Y%m%d_%H%M%S")
                img_path = os.path.join(args.snapshot_dir, f"det_{t_str}_{snapshot_counter:03d}.png")
                json_path = os.path.join(args.snapshot_dir, f"det_{t_str}_{snapshot_counter:03d}.json")

                cv2.imwrite(img_path, annotated)
                data = {
                    "timestamp": time.time(),
                    "num_detections": len(detections),
                    "inference_time_ms": inf_time_ms,
                    "detections": [d.to_dict() for d in detections],
                }
                with open(json_path, "w") as f:
                    json.dump(data, f, indent=2)
                logger.info(f"Saved snapshot #{snapshot_counter} to {img_path} and metadata to {json_path}")

    finally:
        camera.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())

