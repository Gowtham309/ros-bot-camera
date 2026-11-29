"""
Thread-Decoupled Perception and Camera Workers for PySide6 Workstation.

Architecture:
- CameraWorker (QThread): High-speed frame acquisition, health monitoring, and auto-reconnect.
- PerceptionWorker (QThread): Asynchronous execution of YOLO 3D detection and terrain segmentation,
  with stale-frame discarding to maintain real-time responsiveness.
"""

import time
import queue
import logging
from typing import Optional, List, Dict, Any
import numpy as np

from PySide6.QtCore import QThread, Signal, QObject, QMutex, QMutexLocker

from ..camera.realsense_camera import RealSenseCamera, FrameData, CameraHealth
from ..detection.object_detector import ObjectDetector, Detection
from ..segmentation.terrain_segmenter import TerrainSegmenter, TerrainResult

logger = logging.getLogger("rover_vision.gui.threads")


class CameraWorker(QThread):
    """
    Dedicated thread for high-rate RealSense camera acquisition.
    Prevents USB I/O waits from blocking the main GUI event loop.
    """
    frame_ready = Signal(object)        # Emits FrameData
    health_updated = Signal(object)     # Emits CameraHealth
    camera_error = Signal(str)          # Emits error message

    def __init__(self, camera: RealSenseCamera, parent: Optional[QObject] = None):
        super().__init__(parent)
        self.camera = camera
        self._running = False
        self._mutex = QMutex()
        self.apply_filters = True
        self.colormap_type = 20  # COLORMAP_TURBO

    def run(self):
        self._running = True
        logger.info("CameraWorker thread started.")

        # Connect camera if not already started
        if not self.camera.health.is_connected:
            success = self.camera.start()
            if not success:
                self.camera_error.emit(self.camera.health.last_error_msg)

        consecutive_errors = 0

        while self._running:
            try:
                frame_data = self.camera.capture_frame(
                    timeout_ms=1500,
                    apply_filters=self.apply_filters,
                    generate_colormap=True,
                    colormap_type=self.colormap_type,
                )

                if frame_data is not None:
                    consecutive_errors = 0
                    self.frame_ready.emit(frame_data)
                    self.health_updated.emit(self.camera.health)
                else:
                    consecutive_errors += 1
                    self.health_updated.emit(self.camera.health)
                    if consecutive_errors >= 3:
                        logger.warning("Camera frames missing. Attempting auto-reconnect...")
                        self.camera_error.emit("Camera frame acquisition stalled. Reconnecting...")
                        self.camera.reconnect()
                        time.sleep(1.0)

            except Exception as e:
                logger.error(f"Error in CameraWorker loop: {e}")
                self.camera_error.emit(str(e))
                time.sleep(0.5)

            # Yield briefly to maintain CPU efficiency
            self.msleep(5)

        # Clean shutdown
        self.camera.stop()
        logger.info("CameraWorker thread terminated cleanly.")

    def set_filters_enabled(self, enabled: bool):
        self.apply_filters = enabled

    def set_colormap_type(self, colormap_id: int):
        self.colormap_type = colormap_id

    def stop(self):
        self._running = False
        self.wait(2000)


class PerceptionWorker(QThread):
    """
    Dedicated worker thread for 3D Object Detection and Terrain Segmentation.
    Emits structured perception results asynchronously without stalling GUI or camera streaming.
    """
    perception_ready = Signal(object, object, dict)  # (detections, terrain_result, latencies)
    perception_error = Signal(str)

    def __init__(
        self,
        detector: ObjectDetector,
        segmenter: TerrainSegmenter,
        parent: Optional[QObject] = None,
    ):
        super().__init__(parent)
        self.detector = detector
        self.segmenter = segmenter
        self._running = False
        self._mutex = QMutex()
        self._frame_queue = queue.Queue(maxsize=1)  # Buffer size 1: always process freshest frame

    def submit_frame(self, frame_data: FrameData):
        """Submit a new frame for inference; drops older unprocessed frame to prevent pipeline lag."""
        try:
            # Clear old frame if pending
            if self._frame_queue.full():
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self._frame_queue.put_nowait(frame_data)
        except Exception:
            pass

    def run(self):
        self._running = True
        logger.info("PerceptionWorker thread started.")

        while self._running:
            try:
                # Wait for frame with short timeout
                try:
                    frame_data: FrameData = self._frame_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                t0 = time.time()

                # Step 1: 3D Object Detection
                t_det_start = time.time()
                with QMutexLocker(self._mutex):
                    detections = self.detector.detect(
                        frame_data.color_image,
                        depth_meters=frame_data.depth_image_meters,
                        intrinsics=frame_data.color_intrinsics,
                    )
                t_det = (time.time() - t_det_start) * 1000.0

                # Step 2: Semantic Terrain Segmentation
                t_seg_start = time.time()
                with QMutexLocker(self._mutex):
                    terrain_result = self.segmenter.segment(
                        frame_data.color_image,
                        depth_meters=frame_data.depth_image_meters,
                    )
                t_seg = (time.time() - t_seg_start) * 1000.0

                total_lat = (time.time() - t0) * 1000.0
                latencies = {
                    "detection": t_det,
                    "segmentation": t_seg,
                    "total": total_lat,
                }

                self.perception_ready.emit(detections, terrain_result, latencies)

            except Exception as e:
                logger.error(f"Error in PerceptionWorker: {e}")
                self.perception_error.emit(str(e))

        logger.info("PerceptionWorker thread terminated cleanly.")

    def update_detector_params(
        self,
        confidence_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        target_classes: Optional[List[str]] = None,
    ):
        """Thread-safe update of detector parameters."""
        with QMutexLocker(self._mutex):
            self.detector.set_parameters(
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold,
                target_classes=target_classes,
            )

    def update_terrain_params(
        self,
        confidence_threshold: Optional[float] = None,
        roi_top: Optional[float] = None,
    ):
        """Thread-safe update of terrain segmentation parameters."""
        with QMutexLocker(self._mutex):
            self.segmenter.set_parameters(
                confidence_threshold=confidence_threshold,
                roi_top=roi_top,
            )

    def stop(self):
        self._running = False
        self.wait(2000)

