"""
Decoupled Asynchronous Perception Pipeline for Rover Navigation.

Architecture designed for NVIDIA Jetson Nano Developer Kit 4GB:
- Stage 1: Camera acquisition & hardware alignment @ 15 FPS (background thread).
- Stage 2: Latest-frame buffer with automatic stale-frame dropping (bounded size = 1).
- Stage 3: Asynchronous Object Detection with 3D Depth Fusion @ 5-10 FPS.
- Stage 4: Asynchronous Multi-Cue Terrain Recognition @ 5-10 FPS.
- Stage 5: System Telemetry & Thermal Monitoring (PerformanceMonitor).
- Stage 6: Unified Perception Result Aggregation for ROS 2 nodes and GUI.

Ensures GUI rendering or slow inference never blocks camera capture or drops hardware sync.
"""

import time
import threading
import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
import numpy as np

from ..camera.realsense_camera import RealSenseCamera, FrameData, CameraHealth, CameraIntrinsics
from ..detection.object_detector import ObjectDetector, Detection
from ..segmentation.terrain_segmenter import TerrainSegmenter, TerrainResult
from ..hardware.performance_monitor import PerformanceMonitor, SystemTelemetry

logger = logging.getLogger("rover_vision.pipeline")


@dataclass
class PerceptionOutput:
    """Unified synchronized perception output package."""
    timestamp: float
    frame_number: int
    color_image: np.ndarray
    depth_meters: np.ndarray
    depth_colormap: Optional[np.ndarray]
    detections: List[Detection]
    terrain: Optional[TerrainResult]
    camera_health: CameraHealth
    telemetry: SystemTelemetry
    intrinsics: Optional[CameraIntrinsics] = None


class PerceptionPipeline:
    """
    Asynchronous perception manager decoupling camera acquisition,
    YOLOv5n 3D detection, and multi-cue terrain recognition.
    """

    def __init__(self, configs: Optional[Dict[str, Any]] = None):
        self.configs = configs or {}
        
        # Pipeline scheduler configuration
        pipe_cfg = self.configs.get("pipeline", {})
        self.async_mode = bool(pipe_cfg.get("async_mode", True))
        self.target_det_fps = float(pipe_cfg.get("target_detection_fps", 8.0))
        self.target_ter_fps = float(pipe_cfg.get("target_terrain_fps", 8.0))

        # Core subsystems
        self.camera = RealSenseCamera(self.configs.get("camera", {}))
        self.detector = ObjectDetector(self.configs.get("detection", {}))
        self.segmenter = TerrainSegmenter(self.configs.get("segmentation", {}))
        self.monitor = PerformanceMonitor(sample_interval_sec=1.0)

        # Threading state
        self._is_running = False
        self._threads: List[threading.Thread] = []
        self._stop_event = threading.Event()

        # Shared latest-state buffers (single-slot)
        self._frame_lock = threading.Lock()
        self._det_lock = threading.Lock()
        self._ter_lock = threading.Lock()

        self._latest_frame: Optional[FrameData] = None
        self._latest_detections: List[Detection] = []
        self._latest_terrain: Optional[TerrainResult] = None

        logger.info(
            f"PerceptionPipeline initialized (AsyncMode: {self.async_mode}, "
            f"TargetDetFPS: {self.target_det_fps}, TargetTerFPS: {self.target_ter_fps})"
        )

    def start(self) -> bool:
        """Start the camera and perception threads."""
        logger.info("Starting Perception Pipeline...")
        # Start camera with threaded capture enabled if async
        if self.async_mode:
            self.camera.threaded_capture = True

        if not self.camera.start():
            logger.error(f"Failed to start camera in pipeline: {self.camera.health.last_error_msg}")
            return False

        self._is_running = True
        self._stop_event.clear()

        if self.async_mode:
            # 1. Detection worker thread
            t_det = threading.Thread(target=self._detection_worker, daemon=True, name="DetectionWorker")
            # 2. Terrain recognition worker thread
            t_ter = threading.Thread(target=self._terrain_worker, daemon=True, name="TerrainWorker")

            self._threads = [t_det, t_ter]
            for t in self._threads:
                t.start()
            logger.info("Asynchronous vision worker threads started.")

        return True

    def stop(self):
        """Cleanly stop perception threads and camera."""
        if not self._is_running:
            return

        logger.info("Stopping Perception Pipeline...")
        self._is_running = False
        self._stop_event.set()

        for t in self._threads:
            if t.is_alive():
                t.join(timeout=1.5)
        self._threads.clear()

        self.camera.stop()
        logger.info("Perception Pipeline stopped cleanly.")

    def _detection_worker(self):
        """Asynchronous worker for YOLOv5n 3D object detection."""
        interval = 1.0 / max(1.0, self.target_det_fps)
        while not self._stop_event.is_set():
            t_start = time.time()
            frame = self.camera.get_latest_frame(timeout_sec=0.2)
            if frame is not None:
                self.monitor.record_tick("camera")
                t0 = time.time()
                dets = self.detector.detect(
                    frame.color_image,
                    frame.depth_image_meters,
                    frame.color_intrinsics,
                    depth_scale=frame.depth_scale,
                )
                dt_ms = (time.time() - t0) * 1000.0
                self.monitor.record_latency("detection", dt_ms)
                self.monitor.record_tick("detection")

                with self._det_lock:
                    self._latest_detections = dets

            # Pace to target detection rate
            elapsed = time.time() - t_start
            sleep_time = interval - elapsed
            if sleep_time > 0.002:
                time.sleep(sleep_time)

    def _terrain_worker(self):
        """Asynchronous worker for multi-cue terrain recognition."""
        interval = 1.0 / max(1.0, self.target_ter_fps)
        while not self._stop_event.is_set():
            t_start = time.time()
            frame = self.camera.get_latest_frame(timeout_sec=0.2)
            if frame is not None:
                t0 = time.time()
                ter = self.segmenter.segment(frame.color_image, frame.depth_image_meters)
                dt_ms = (time.time() - t0) * 1000.0
                self.monitor.record_latency("terrain", dt_ms)
                self.monitor.record_tick("terrain")

                with self._ter_lock:
                    self._latest_terrain = ter

            # Pace to target terrain rate
            elapsed = time.time() - t_start
            sleep_time = interval - elapsed
            if sleep_time > 0.002:
                time.sleep(sleep_time)

    def get_latest_output(self, timeout_sec: float = 0.5) -> Optional[PerceptionOutput]:
        """
        Retrieve the latest unified perception output package.
        Non-blocking query suitable for high-rate GUI rendering or ROS 2 publishers.
        """
        frame = self.camera.get_latest_frame(timeout_sec=timeout_sec)
        if frame is None:
            return None

        self.monitor.record_tick("pipeline")
        telemetry = self.monitor.sample()

        with self._det_lock:
            dets = list(self._latest_detections)
        with self._ter_lock:
            ter = self._latest_terrain

        return PerceptionOutput(
            timestamp=frame.system_timestamp,
            frame_number=frame.frame_number,
            color_image=frame.color_image,
            depth_meters=frame.depth_image_meters,
            depth_colormap=frame.depth_colormap,
            detections=dets,
            terrain=ter,
            camera_health=self.camera.health,
            telemetry=telemetry,
            intrinsics=frame.color_intrinsics,
        )

    def step_synchronous(self) -> Optional[PerceptionOutput]:
        """
        Single-step execution for testing, benchmarking, or headless scripts.
        Captures one frame, processes detection and terrain sequentially.
        """
        frame = self.camera.capture_frame(timeout_ms=2000, apply_filters=True, generate_colormap=True)
        if frame is None:
            return None

        self.monitor.record_tick("camera")

        # Object Detection
        t0 = time.time()
        dets = self.detector.detect(
            frame.color_image,
            frame.depth_image_meters,
            frame.color_intrinsics,
            depth_scale=frame.depth_scale,
        )
        self.monitor.record_latency("detection", (time.time() - t0) * 1000.0)
        self.monitor.record_tick("detection")

        # Terrain Recognition
        t1 = time.time()
        ter = self.segmenter.segment(frame.color_image, frame.depth_image_meters)
        self.monitor.record_latency("terrain", (time.time() - t1) * 1000.0)
        self.monitor.record_tick("terrain")

        self.monitor.record_tick("pipeline")
        telemetry = self.monitor.sample()

        return PerceptionOutput(
            timestamp=frame.system_timestamp,
            frame_number=frame.frame_number,
            color_image=frame.color_image,
            depth_meters=frame.depth_image_meters,
            depth_colormap=frame.depth_colormap,
            detections=dets,
            terrain=ter,
            camera_health=self.camera.health,
            telemetry=telemetry,
            intrinsics=frame.color_intrinsics,
        )

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
