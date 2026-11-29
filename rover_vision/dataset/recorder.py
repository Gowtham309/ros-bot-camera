"""
Dataset Recording and Sequence Export Module.

Records synchronized RGB-D sequences with millisecond timestamps, dynamic camera
intrinsics, raw 16-bit depth maps, metric conversions, and reliability metadata.
Ensures clean, standardized structure for offline training, benchmarking, and playback.
"""

import os
import json
import time
import logging
from typing import Optional, Dict, Any
import numpy as np
import cv2

from ..camera.realsense_camera import FrameData, CameraIntrinsics, CameraHealth

logger = logging.getLogger("rover_vision.dataset")


class DatasetRecorder:
    """Synchronized RGB-D sequence recorder."""

    def __init__(self, output_dir: str, session_name: Optional[str] = None):
        if session_name is None:
            session_name = time.strftime("session_%Y%m%d_%H%M%S")
        self.session_dir = os.path.join(output_dir, session_name)
        self.rgb_dir = os.path.join(self.session_dir, "rgb")
        self.depth_dir = os.path.join(self.session_dir, "depth_raw16")
        self.depth_metric_dir = os.path.join(self.session_dir, "depth_metric_npy")
        self.metadata_dir = os.path.join(self.session_dir, "metadata")

        os.makedirs(self.rgb_dir, exist_ok=True)
        os.makedirs(self.depth_dir, exist_ok=True)
        os.makedirs(self.depth_metric_dir, exist_ok=True)
        os.makedirs(self.metadata_dir, exist_ok=True)

        self.recorded_count = 0
        self.is_recording = False
        self._intrinsics_saved = False

    def save_intrinsics(self, color_intrinsics: CameraIntrinsics, depth_intrinsics: CameraIntrinsics, depth_scale: float):
        """Save camera intrinsics and sensor depth scale to session header."""
        header_path = os.path.join(self.session_dir, "intrinsics.json")
        data = {
            "depth_scale_meters_per_unit": depth_scale,
            "color_intrinsics": color_intrinsics.to_dict() if color_intrinsics else None,
            "depth_intrinsics": depth_intrinsics.to_dict() if depth_intrinsics else None,
        }
        with open(header_path, "w") as f:
            json.dump(data, f, indent=2)
        self._intrinsics_saved = True
        logger.info(f"Saved session intrinsics to {header_path}")

    def record_frame(self, frame_data: FrameData, health: Optional[CameraHealth] = None) -> bool:
        """
        Save a synchronized RGB-D frame pair and associated metadata.
        """
        if not self._intrinsics_saved and frame_data.color_intrinsics:
            self.save_intrinsics(
                frame_data.color_intrinsics,
                frame_data.depth_intrinsics or frame_data.color_intrinsics,
                frame_data.depth_scale,
            )

        self.recorded_count += 1
        prefix = f"frame_{self.recorded_count:06d}_{int(frame_data.timestamp_ms)}"

        # 1. Save RGB image (PNG)
        rgb_path = os.path.join(self.rgb_dir, f"{prefix}.png")
        cv2.imwrite(rgb_path, frame_data.color_image)

        # 2. Save Raw Depth image (16-bit PNG)
        depth_path = os.path.join(self.depth_dir, f"{prefix}.png")
        cv2.imwrite(depth_path, frame_data.depth_image_raw)

        # 3. Save Metric Depth array (.npy float32)
        metric_npy_path = os.path.join(self.depth_metric_dir, f"{prefix}.npy")
        np.save(metric_npy_path, frame_data.depth_image_meters)

        # 4. Save Frame Metadata JSON
        meta = {
            "frame_index": self.recorded_count,
            "timestamp_camera_ms": frame_data.timestamp_ms,
            "system_time_epoch": time.time(),
            "depth_scale": frame_data.depth_scale,
            "valid_depth_ratio": health.valid_depth_ratio if health else 0.0,
            "frame_delay_ms": health.frame_delay_ms if health else 0.0,
            "fps_actual": health.fps_actual if health else 0.0,
            "is_healthy": health.is_healthy if health else True,
            "rgb_file": os.path.relpath(rgb_path, self.session_dir),
            "depth_file": os.path.relpath(depth_path, self.session_dir),
            "depth_npy_file": os.path.relpath(metric_npy_path, self.session_dir),
        }
        meta_path = os.path.join(self.metadata_dir, f"{prefix}.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        return True

    def close(self):
        """Finalize recording session metadata."""
        summary_path = os.path.join(self.session_dir, "session_summary.json")
        summary = {
            "total_frames_recorded": self.recorded_count,
            "session_directory": self.session_dir,
            "end_time_epoch": time.time(),
        }
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Session finished. Total {self.recorded_count} frames saved to {self.session_dir}")

