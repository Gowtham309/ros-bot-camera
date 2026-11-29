"""
Reliability and Diagnostics Subsystem for Rover Vision.

Tracks:
- Camera stream health (RGB FPS, Depth FPS, frame delay, dropped frames).
- Processing pipeline latency (detection, terrain segmentation, total end-to-end).
- Depth measurement validity ratio and object depth confidence.
- Host system resource telemetry (CPU %, RAM MB).
- Error log history and diagnostics report export.
"""

import os
import time
import json
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import psutil

logger = logging.getLogger("rover_vision.reliability")


@dataclass
class DiagnosticsSnapshot:
    """Point-in-time performance and reliability metrics."""
    timestamp: float
    camera_connected: bool
    connection_status: str
    sensor_fps: float
    pipeline_fps: float
    total_latency_ms: float
    detection_latency_ms: float
    terrain_latency_ms: float
    valid_depth_ratio: float
    dropped_frames_count: int
    object_count: int
    cpu_percent: float
    ram_mb: float


class DiagnosticsManager:
    """
    Central performance and reliability monitoring subsystem.
    Maintains rolling ring buffers for real-time telemetry plotting.
    """

    def __init__(self, history_len: int = 120):
        self.history_len = history_len

        # Rolling history buffers for real-time graphs
        self.timestamps: deque = deque(maxlen=history_len)
        self.sensor_fps_history: deque = deque(maxlen=history_len)
        self.pipeline_fps_history: deque = deque(maxlen=history_len)
        self.total_latency_history: deque = deque(maxlen=history_len)
        self.detection_latency_history: deque = deque(maxlen=history_len)
        self.terrain_latency_history: deque = deque(maxlen=history_len)
        self.valid_depth_history: deque = deque(maxlen=history_len)
        self.object_count_history: deque = deque(maxlen=history_len)
        self.cpu_history: deque = deque(maxlen=history_len)
        self.ram_history: deque = deque(maxlen=history_len)

        # Error and event logs
        self.error_logs: deque = deque(maxlen=200)

        # Process monitor
        self._process = psutil.Process()
        self._last_cpu_time = time.time()
        self._cached_cpu = 0.0

    def log_error(self, message: str, level: str = "ERROR"):
        """Record an error or warning message with timestamp."""
        entry = {
            "timestamp": time.strftime("%H:%M:%S"),
            "level": level,
            "message": message,
        }
        self.error_logs.append(entry)
        if level == "ERROR":
            logger.error(message)
        else:
            logger.warning(message)

    def update(
        self,
        camera_health,
        detection_lat_ms: float,
        terrain_lat_ms: float,
        object_count: int,
    ) -> DiagnosticsSnapshot:
        """Record one iteration of pipeline metrics into the rolling telemetry buffers."""
        now = time.time()
        total_lat = detection_lat_ms + terrain_lat_ms
        pipeline_fps = 1000.0 / total_lat if total_lat > 0 else camera_health.fps_actual

        # Measure host resources (sampled periodically to minimize overhead)
        if now - self._last_cpu_time >= 0.5:
            self._cached_cpu = psutil.cpu_percent(interval=None)
            self._last_cpu_time = now

        try:
            ram_mb = self._process.memory_info().rss / (1024 * 1024)
        except Exception:
            ram_mb = 0.0

        snapshot = DiagnosticsSnapshot(
            timestamp=now,
            camera_connected=camera_health.is_connected,
            connection_status=camera_health.connection_status,
            sensor_fps=camera_health.fps_actual,
            pipeline_fps=pipeline_fps,
            total_latency_ms=total_lat,
            detection_latency_ms=detection_lat_ms,
            terrain_latency_ms=terrain_lat_ms,
            valid_depth_ratio=camera_health.valid_depth_ratio,
            dropped_frames_count=camera_health.total_dropped_frames,
            object_count=object_count,
            cpu_percent=self._cached_cpu,
            ram_mb=ram_mb,
        )

        # Append to rolling buffers
        self.timestamps.append(now)
        self.sensor_fps_history.append(snapshot.sensor_fps)
        self.pipeline_fps_history.append(snapshot.pipeline_fps)
        self.total_latency_history.append(snapshot.total_latency_ms)
        self.detection_latency_history.append(snapshot.detection_latency_ms)
        self.terrain_latency_history.append(snapshot.terrain_latency_ms)
        self.valid_depth_history.append(snapshot.valid_depth_ratio * 100.0)  # percentage
        self.object_count_history.append(snapshot.object_count)
        self.cpu_history.append(snapshot.cpu_percent)
        self.ram_history.append(snapshot.ram_mb)

        # Track errors from camera health
        if camera_health.last_error_msg and (len(self.error_logs) == 0 or self.error_logs[-1]["message"] != camera_health.last_error_msg):
            self.log_error(camera_health.last_error_msg, "WARNING" if camera_health.is_healthy else "ERROR")

        return snapshot

    def export_report(self, filepath: str) -> bool:
        """Export current diagnostics and historical summary to JSON."""
        data = {
            "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "summary": {
                "mean_sensor_fps": round(float(sum(self.sensor_fps_history) / max(1, len(self.sensor_fps_history))), 1),
                "mean_latency_ms": round(float(sum(self.total_latency_history) / max(1, len(self.total_latency_history))), 1),
                "mean_valid_depth_pct": round(float(sum(self.valid_depth_history) / max(1, len(self.valid_depth_history))), 1),
                "mean_cpu_pct": round(float(sum(self.cpu_history) / max(1, len(self.cpu_history))), 1),
                "current_ram_mb": round(self.ram_history[-1], 1) if self.ram_history else 0.0,
            },
            "recent_errors": list(self.error_logs),
        }
        try:
            with open(filepath, "w") as f:
                json.dump(data, f, indent=2)
            logger.info(f"Diagnostics report exported to {filepath}")
            return True
        except Exception as e:
            logger.error(f"Failed to export diagnostics report: {e}")
            return False

