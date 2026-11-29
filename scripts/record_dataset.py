"""
Dataset Recording Script for RealSense RGB-D Sequences.

Usage:
    python scripts/record_dataset.py --num-frames 50 --output data/raw
"""

import os
import sys
import time
import argparse
import logging

# Ensure project root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import yaml
from rover_vision.camera.realsense_camera import RealSenseCamera
from rover_vision.dataset.recorder import DatasetRecorder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("recorder_cli")


def main():
    parser = argparse.ArgumentParser(description="Record synchronized RealSense RGB-D datasets")
    parser.add_argument("--num-frames", type=int, default=30, help="Number of frames to record")
    parser.add_argument("--output", type=str, default="data/raw", help="Output directory")
    parser.add_argument("--session", type=str, default=None, help="Optional session subfolder name")
    args = parser.parse_args()

    # Load camera configuration
    config_path = os.path.join(os.path.dirname(__file__), "..", "config", "camera.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    camera = RealSenseCamera(config)
    recorder = DatasetRecorder(output_dir=args.output, session_name=args.session)

    logger.info(f"Connecting to RealSense camera...")
    if not camera.start():
        logger.error("Could not start RealSense camera.")
        return 1

    try:
        logger.info(f"Starting recording of {args.num_frames} frames into {recorder.session_dir}...")
        for i in range(args.num_frames):
            frame = camera.capture_frame(timeout_ms=2000, apply_filters=True)
            if frame is not None:
                recorder.record_frame(frame, camera.health)
                if (i + 1) % 10 == 0 or (i + 1) == args.num_frames:
                    logger.info(
                        f"Recorded [{i+1}/{args.num_frames}] frames (FPS: {camera.health.fps_actual:.1f}, "
                        f"Valid Depth: {camera.health.valid_depth_ratio:.1%})"
                    )
            else:
                logger.warning(f"Frame {i+1} dropped or timed out.")
            time.sleep(0.01)

        recorder.close()
        logger.info(f"Dataset successfully recorded in {recorder.session_dir}")
        return 0

    finally:
        camera.stop()


if __name__ == "__main__":
    sys.exit(main())

