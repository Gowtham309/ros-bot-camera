"""
Intel RealSense D435i Camera Interface Module.

Provides robust RGB-D acquisition, depth-to-color alignment, intrinsic retrieval,
separation of raw and filtered depth, metric distance conversions, post-processing
filters, disconnection recovery, and comprehensive camera health monitoring.
"""

import time
import threading
import logging
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any
import numpy as np
import pyrealsense2 as rs
import cv2

logger = logging.getLogger("rover_vision.camera")


@dataclass
class CameraIntrinsics:
    """Camera intrinsic parameters for 3D projection/deprojection."""
    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float
    model: str
    coeffs: list

    def to_dict(self) -> Dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "ppx": self.ppx,
            "ppy": self.ppy,
            "model": self.model,
            "coeffs": self.coeffs,
        }

    def to_matrix(self) -> np.ndarray:
        """Return 3x3 intrinsic matrix K."""
        return np.array([
            [self.fx, 0.0, self.ppx],
            [0.0, self.fy, self.ppy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)


@dataclass
class CameraHealth:
    """Real-time health and diagnostic status of the RealSense camera."""
    is_connected: bool = False
    connection_status: str = "DISCONNECTED"  # "CONNECTED", "WARNING", "DISCONNECTED"
    device_name: str = "Unknown"
    serial_number: str = "Unknown"
    firmware_version: str = "Unknown"
    usb_type_descriptor: str = "Unknown"
    rgb_fps: float = 0.0
    depth_fps: float = 0.0
    fps_actual: float = 0.0
    frame_delay_ms: float = 0.0
    valid_depth_ratio: float = 0.0
    consecutive_dropped_frames: int = 0
    total_dropped_frames: int = 0
    reconnect_count: int = 0
    last_error_msg: str = ""
    is_healthy: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_connected": self.is_connected,
            "connection_status": self.connection_status,
            "device_name": self.device_name,
            "serial_number": self.serial_number,
            "firmware_version": self.firmware_version,
            "usb_type_descriptor": self.usb_type_descriptor,
            "rgb_fps": round(self.rgb_fps, 1),
            "depth_fps": round(self.depth_fps, 1),
            "fps_actual": round(self.fps_actual, 1),
            "frame_delay_ms": round(self.frame_delay_ms, 1),
            "valid_depth_ratio": round(self.valid_depth_ratio, 3),
            "consecutive_dropped_frames": self.consecutive_dropped_frames,
            "total_dropped_frames": self.total_dropped_frames,
            "reconnect_count": self.reconnect_count,
            "is_healthy": self.is_healthy,
        }


@dataclass
class FrameData:
    """Synchronized and aligned RGB-D frame package with raw and filtered depth separation."""
    color_image: np.ndarray             # (H, W, 3) uint8 BGR
    depth_image_raw: np.ndarray         # (H, W) uint16 raw depth units
    depth_image_meters: np.ndarray      # (H, W) float32 filtered metric depth (default used for perception)
    depth_raw_meters: np.ndarray        # (H, W) float32 unfiltered metric depth
    depth_colormap: Optional[np.ndarray] = None  # (H, W, 3) uint8 colormap for visualization
    timestamp_ms: float = 0.0           # Hardware timestamp from camera (ms)
    system_timestamp: float = 0.0       # Host arrival epoch time (seconds)
    frame_number: int = 0
    depth_scale: float = 0.001          # Conversion factor from raw depth to meters
    color_intrinsics: Optional[CameraIntrinsics] = None
    depth_intrinsics: Optional[CameraIntrinsics] = None


class RealSenseCamera:
    """
    Hardware interface for Intel RealSense D435i / D400 series.
    
    Supports:
    - RGB and Depth streaming with hardware synchronization.
    - Depth-to-Color stream alignment.
    - Raw and Filtered depth separation.
    - Full intrinsic parameter extraction.
    - Metric distance conversions, axial depth Z, and Euclidean range R.
    - Configurable post-processing filter pipeline with runtime toggling.
    - Real-time sensor health monitoring and automatic reconnect on disconnection.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        cam_cfg = self.config.get("camera", {})

        # Resolution and framerate
        color_cfg = cam_cfg.get("color", {})
        self.color_width = int(color_cfg.get("width", 640))
        self.color_height = int(color_cfg.get("height", 480))
        self.color_fps = int(color_cfg.get("fps", 15))

        depth_cfg = cam_cfg.get("depth", {})
        self.depth_width = int(depth_cfg.get("width", 640))
        self.depth_height = int(depth_cfg.get("height", 480))
        self.depth_fps = int(depth_cfg.get("fps", 15))

        self.align_to_color = cam_cfg.get("align_depth_to_color", True)
        self.serial_number = cam_cfg.get("serial_number", "")

        # Health thresholds
        health_cfg = cam_cfg.get("health", {})
        self.max_frame_delay_sec = float(health_cfg.get("max_frame_delay_sec", 1.0))
        self.min_valid_depth_ratio = float(health_cfg.get("min_valid_depth_ratio", 0.35))
        self.reconnect_attempts = int(health_cfg.get("reconnect_attempts", 3))

        # RealSense pipeline and state
        self.pipeline: Optional[rs.pipeline] = None
        self.pipeline_profile: Optional[rs.pipeline_profile] = None
        self.align: Optional[rs.align] = None
        self.depth_scale: float = 0.001
        self.color_intrinsics: Optional[CameraIntrinsics] = None
        self.depth_intrinsics: Optional[CameraIntrinsics] = None
        self._rs_color_intrinsics: Optional[rs.intrinsics] = None
        self._rs_depth_intrinsics: Optional[rs.intrinsics] = None

        # Filter settings and objects
        self._filter_cfg = cam_cfg.get("filters", {})
        self._init_filters(self._filter_cfg)

        # Health state tracking
        self.health = CameraHealth()
        self._last_frame_time = 0.0
        self._frame_count = 0
        self._fps_timer = time.time()
        self._fps_counter = 0

        # Threaded non-blocking capture buffer (Jetson Nano latest-frame strategy)
        self.threaded_capture = bool(cam_cfg.get("threaded_capture", False))
        self._capture_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._latest_frame: Optional[FrameData] = None

    def _init_filters(self, filter_cfg: Dict[str, Any]):
        """Initialize RealSense post-processing depth filters."""
        self.enable_decimation = filter_cfg.get("enable_decimation", False)
        self.enable_spatial = filter_cfg.get("enable_spatial", True)
        self.enable_temporal = filter_cfg.get("enable_temporal", True)
        self.enable_hole_filling = filter_cfg.get("enable_hole_filling", True)
        self.enable_threshold = filter_cfg.get("enable_threshold", True)

        self.decimation_filter = rs.decimation_filter()
        if "decimation_magnitude" in filter_cfg:
            self.decimation_filter.set_option(
                rs.option.filter_magnitude, float(filter_cfg["decimation_magnitude"])
            )

        self.spatial_filter = rs.spatial_filter()
        if "spatial_smooth_alpha" in filter_cfg:
            self.spatial_filter.set_option(
                rs.option.filter_smooth_alpha, float(filter_cfg["spatial_smooth_alpha"])
            )
        if "spatial_smooth_delta" in filter_cfg:
            self.spatial_filter.set_option(
                rs.option.filter_smooth_delta, float(filter_cfg["spatial_smooth_delta"])
            )

        self.temporal_filter = rs.temporal_filter()
        if "temporal_smooth_alpha" in filter_cfg:
            self.temporal_filter.set_option(
                rs.option.filter_smooth_alpha, float(filter_cfg["temporal_smooth_alpha"])
            )
        if "temporal_smooth_delta" in filter_cfg:
            self.temporal_filter.set_option(
                rs.option.filter_smooth_delta, float(filter_cfg["temporal_smooth_delta"])
            )

        self.hole_filling_filter = rs.hole_filling_filter()
        if "hole_filling_mode" in filter_cfg:
            self.hole_filling_filter.set_option(
                rs.option.holes_fill, float(filter_cfg["hole_filling_mode"])
            )

        self.threshold_filter = rs.threshold_filter()
        min_dist = float(filter_cfg.get("min_distance_m", 0.15))
        max_dist = float(filter_cfg.get("max_distance_m", 6.0))
        self.threshold_filter.set_option(rs.option.min_distance, min_dist)
        self.threshold_filter.set_option(rs.option.max_distance, max_dist)

    def set_filter_state(
        self,
        spatial: Optional[bool] = None,
        temporal: Optional[bool] = None,
        hole_filling: Optional[bool] = None,
        threshold: Optional[bool] = None,
    ):
        """Update post-processing filter enable flags at runtime."""
        if spatial is not None:
            self.enable_spatial = spatial
        if temporal is not None:
            self.enable_temporal = temporal
        if hole_filling is not None:
            self.enable_hole_filling = hole_filling
        if threshold is not None:
            self.enable_threshold = threshold
        logger.info(
            f"Filters updated: Spatial={self.enable_spatial}, Temporal={self.enable_temporal}, "
            f"HoleFilling={self.enable_hole_filling}, Threshold={self.enable_threshold}"
        )

    def start(self) -> bool:
        """
        Connect to RealSense device and start RGB + Depth streaming.
        Returns True if successful, False otherwise.
        """
        try:
            logger.info("Initializing RealSense pipeline...")
            self.pipeline = rs.pipeline()
            config = rs.config()

            if self.serial_number:
                config.enable_device(self.serial_number)

            config.enable_stream(
                rs.stream.color,
                self.color_width,
                self.color_height,
                rs.format.bgr8,
                self.color_fps,
            )
            config.enable_stream(
                rs.stream.depth,
                self.depth_width,
                self.depth_height,
                rs.format.z16,
                self.depth_fps,
            )

            # Start pipeline
            self.pipeline_profile = self.pipeline.start(config)

            # Retrieve device information
            device = self.pipeline_profile.get_device()
            self.health.device_name = device.get_info(rs.camera_info.name)
            self.health.serial_number = device.get_info(rs.camera_info.serial_number)
            self.health.firmware_version = device.get_info(rs.camera_info.firmware_version)
            if device.supports(rs.camera_info.usb_type_descriptor):
                self.health.usb_type_descriptor = device.get_info(rs.camera_info.usb_type_descriptor)
                if "2." in self.health.usb_type_descriptor:
                    logger.warning(
                        f"RealSense camera negotiated {self.health.usb_type_descriptor} (USB 2.0/2.1)! "
                        f"Operating at USB 2 speeds limits bandwidth and can cause frame drops. "
                        f"For NVIDIA Jetson Nano, ensure camera is plugged into a blue USB 3.0 port with an authentic USB 3 cable."
                    )

            logger.info(
                f"Connected to {self.health.device_name} (S/N: {self.health.serial_number}, "
                f"FW: {self.health.firmware_version}, USB: {self.health.usb_type_descriptor})"
            )

            # Retrieve depth scale
            depth_sensor = device.first_depth_sensor()
            self.depth_scale = depth_sensor.get_depth_scale()
            logger.info(f"Depth scale: {self.depth_scale:.6f} meters per unit")

            # Setup alignment
            if self.align_to_color:
                self.align = rs.align(rs.stream.color)
                logger.info("Depth-to-Color hardware alignment enabled.")

            # Warm-up camera and extract intrinsics
            self._warmup_and_extract_intrinsics()

            self.health.is_connected = True
            self.health.connection_status = "CONNECTED"
            self.health.is_healthy = True
            self.health.last_error_msg = ""
            self._last_frame_time = time.time()

            if self.threaded_capture:
                self.start_threaded_capture()

            return True

        except Exception as e:
            err_msg = str(e)
            if "busy" in err_msg.lower():
                err_msg = (
                    f"Device or resource busy: Intel RealSense D435i is locked by another process "
                    f"(such as 'realsense-viewer.exe' or Windows Camera app). "
                    f"Please close RealSense Viewer or any other app using the camera and retry."
                )
            self.health.is_connected = False
            self.health.connection_status = "DISCONNECTED"
            self.health.is_healthy = False
            self.health.last_error_msg = err_msg
            logger.error(f"Failed to start RealSense camera: {err_msg}")
            if self.pipeline:
                try:
                    self.pipeline.stop()
                except Exception:
                    pass
                self.pipeline = None
            return False

    def reconnect(self) -> bool:
        """Attempt to recover from camera disconnection."""
        self.health.reconnect_count += 1
        logger.warning(f"Attempting camera reconnection (attempt #{self.health.reconnect_count})...")
        self.stop()
        time.sleep(1.0)
        return self.start()

    def _warmup_and_extract_intrinsics(self, warmup_frames: int = 10):
        """Warm up auto-exposure and query camera intrinsics directly from stream profile."""
        logger.info(f"Warming up camera sensor ({warmup_frames} frames)...")
        for _ in range(warmup_frames):
            self.pipeline.wait_for_frames(5000)

        # Get stream profiles and intrinsics
        color_stream = self.pipeline_profile.get_stream(rs.stream.color).as_video_stream_profile()
        depth_stream = self.pipeline_profile.get_stream(rs.stream.depth).as_video_stream_profile()

        c_intr = color_stream.get_intrinsics()
        d_intr = depth_stream.get_intrinsics()

        self._rs_color_intrinsics = c_intr
        self._rs_depth_intrinsics = d_intr

        self.color_intrinsics = CameraIntrinsics(
            width=c_intr.width,
            height=c_intr.height,
            fx=c_intr.fx,
            fy=c_intr.fy,
            ppx=c_intr.ppx,
            ppy=c_intr.ppy,
            model=str(c_intr.model),
            coeffs=list(c_intr.coeffs),
        )

        self.depth_intrinsics = CameraIntrinsics(
            width=d_intr.width,
            height=d_intr.height,
            fx=d_intr.fx,
            fy=d_intr.fy,
            ppx=d_intr.ppx,
            ppy=d_intr.ppy,
            model=str(d_intr.model),
            coeffs=list(d_intr.coeffs),
        )

    def capture_frame(
        self,
        timeout_ms: int = 2000,
        apply_filters: bool = True,
        generate_colormap: bool = True,
        colormap_type: int = cv2.COLORMAP_TURBO,
        max_colormap_depth_m: float = 5.0,
    ) -> Optional[FrameData]:
        """
        Capture a synchronized RGB-D frame pair.
        Returns FrameData with separated raw and filtered depth.
        """
        if not self.pipeline:
            self.health.last_error_msg = "Pipeline not started"
            self.health.connection_status = "DISCONNECTED"
            self.health.is_healthy = False
            return None

        try:
            frames = self.pipeline.wait_for_frames(timeout_ms)
            now = time.time()
            frame_delay = now - self._last_frame_time
            self._last_frame_time = now
            self.health.frame_delay_ms = frame_delay * 1000.0

            # Compute actual FPS
            self._fps_counter += 1
            if now - self._fps_timer >= 1.0:
                self.health.fps_actual = self._fps_counter / (now - self._fps_timer)
                self.health.rgb_fps = self.health.fps_actual
                self.health.depth_fps = self.health.fps_actual
                self._fps_counter = 0
                self._fps_timer = now

            # Align depth to color
            if self.align:
                frames = self.align.process(frames)

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()

            if not color_frame or not depth_frame:
                self.health.consecutive_dropped_frames += 1
                self.health.total_dropped_frames += 1
                logger.warning("Incomplete frame pair received.")
                if self.health.consecutive_dropped_frames > 5:
                    self.health.connection_status = "WARNING"
                    self.health.is_healthy = False
                return None

            self.health.consecutive_dropped_frames = 0
            self.health.connection_status = "CONNECTED"

            # Raw un-filtered depth
            raw_depth_u16 = np.asanyarray(depth_frame.get_data())
            raw_depth_meters = raw_depth_u16.astype(np.float32) * self.depth_scale

            # Apply post-processing depth filters if requested
            filtered_depth_frame = depth_frame
            if apply_filters:
                if self.enable_threshold:
                    filtered_depth_frame = self.threshold_filter.process(filtered_depth_frame)
                if self.enable_spatial:
                    filtered_depth_frame = self.spatial_filter.process(filtered_depth_frame)
                if self.enable_temporal:
                    filtered_depth_frame = self.temporal_filter.process(filtered_depth_frame)
                if self.enable_hole_filling:
                    filtered_depth_frame = self.hole_filling_filter.process(filtered_depth_frame)

            filtered_depth_u16 = np.asanyarray(filtered_depth_frame.get_data())
            filtered_depth_meters = filtered_depth_u16.astype(np.float32) * self.depth_scale

            # Color image
            color_img = np.asanyarray(color_frame.get_data())

            # Depth colormap for visualization
            depth_colormap = None
            if generate_colormap:
                clipped = np.clip(filtered_depth_meters, 0.15, max_colormap_depth_m)
                norm_depth = ((clipped - 0.15) / (max_colormap_depth_m - 0.15) * 255.0).astype(np.uint8)
                norm_depth = 255 - norm_depth
                norm_depth[filtered_depth_u16 == 0] = 0
                depth_colormap = cv2.applyColorMap(norm_depth, colormap_type)
                depth_colormap[filtered_depth_u16 == 0] = [0, 0, 0]

            # Depth validity calculation
            h, w = filtered_depth_meters.shape
            ground_roi = filtered_depth_meters[int(h * 0.3):, :]
            total_roi_pixels = ground_roi.size
            valid_roi_pixels = np.count_nonzero(ground_roi > 0.05)
            valid_ratio = valid_roi_pixels / float(total_roi_pixels) if total_roi_pixels > 0 else 0.0
            self.health.valid_depth_ratio = float(valid_ratio)

            # Health validation
            if frame_delay > self.max_frame_delay_sec:
                self.health.connection_status = "WARNING"
                self.health.last_error_msg = f"High frame latency: {frame_delay:.2f}s"
            elif valid_ratio < self.min_valid_depth_ratio:
                self.health.connection_status = "WARNING"
            else:
                self.health.connection_status = "CONNECTED"
                self.health.is_healthy = True
                self.health.last_error_msg = ""

            self._frame_count += 1

            return FrameData(
                color_image=color_img,
                depth_image_raw=filtered_depth_u16,
                depth_image_meters=filtered_depth_meters,
                depth_raw_meters=raw_depth_meters,
                depth_colormap=depth_colormap,
                timestamp_ms=frames.get_timestamp(),
                system_timestamp=now,
                frame_number=self._frame_count,
                depth_scale=self.depth_scale,
                color_intrinsics=self.color_intrinsics,
                depth_intrinsics=self.depth_intrinsics,
            )

        except Exception as e:
            self.health.consecutive_dropped_frames += 1
            self.health.total_dropped_frames += 1
            self.health.last_error_msg = str(e)
            self.health.connection_status = "DISCONNECTED"
            self.health.is_healthy = False
            logger.error(f"Error capturing frame: {e}")
            return None

    def deproject_pixel_to_point(self, u: float, v: float, depth_m: float) -> Optional[np.ndarray]:
        """
        Convert 2D pixel (u, v) and metric depth Z into a 3D point (X, Y, Z)
        in the camera optical coordinate frame (X: right, Y: down, Z: forward).
        """
        if depth_m <= 0.0 or not self._rs_color_intrinsics:
            return None
        point_3d = rs.rs2_deproject_pixel_to_point(
            self._rs_color_intrinsics, [float(u), float(v)], float(depth_m)
        )
        return np.array(point_3d, dtype=np.float32)

    def deproject_depth_image(self, depth_meters: np.ndarray, subsample_step: int = 2) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fast vectorized deprojection of 2D depth map into 3D pointcloud (N, 3).
        """
        h, w = depth_meters.shape
        intr = self.color_intrinsics if self.align_to_color else self.depth_intrinsics
        if intr is None:
            raise ValueError("Intrinsics not initialized.")

        v_grid, u_grid = np.mgrid[0:h:subsample_step, 0:w:subsample_step]
        z_vals = depth_meters[0:h:subsample_step, 0:w:subsample_step]

        valid_mask = (z_vals > 0.15) & (z_vals < 8.0)
        z = z_vals[valid_mask]
        u = u_grid[valid_mask]
        v = v_grid[valid_mask]

        x = (u - intr.ppx) * z / intr.fx
        y = (v - intr.ppy) * z / intr.fy

        points_3d = np.column_stack((x, y, z))
        pixel_coords = np.column_stack((v, u))
        return points_3d, pixel_coords

    def get_robust_depth_in_region(
        self,
        depth_meters: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        percentile_low: float = 15.0,
        percentile_high: float = 85.0,
        min_valid_samples: int = 10,
    ) -> Tuple[float, float]:
        """
        Extract a robust depth estimate and confidence from a bounding region.
        Returns (median_depth, confidence).
        """
        h, w = depth_meters.shape
        x1 = max(0, min(w - 1, int(x1)))
        x2 = max(0, min(w - 1, int(x2)))
        y1 = max(0, min(h - 1, int(y1)))
        y2 = max(0, min(h - 1, int(y2)))

        if x2 <= x1 or y2 <= y1:
            return 0.0, 0.0

        region = depth_meters[y1:y2, x1:x2]
        total_pixels = region.size
        valid_depths = region[(region > 0.10) & (region < 10.0)]

        if len(valid_depths) < min_valid_samples:
            return 0.0, 0.0

        valid_ratio = len(valid_depths) / float(total_pixels)
        p_low = np.percentile(valid_depths, percentile_low)
        p_high = np.percentile(valid_depths, percentile_high)
        trimmed = valid_depths[(valid_depths >= p_low) & (valid_depths <= p_high)]

        if len(trimmed) == 0:
            median_depth = float(np.median(valid_depths))
        else:
            median_depth = float(np.median(trimmed))

        std_dev = float(np.std(trimmed)) if len(trimmed) > 1 else 0.0
        consistency = max(0.0, 1.0 - (std_dev / (median_depth + 1e-4)))
        confidence = float(np.clip(valid_ratio * 0.7 + consistency * 0.3, 0.0, 1.0))

        return median_depth, confidence

    def start_threaded_capture(self):
        """Start background frame grabber to ensure non-blocking latest-frame delivery."""
        if self._capture_thread is not None and self._capture_thread.is_alive():
            return
        self._stop_event.clear()
        self.threaded_capture = True
        self._capture_thread = threading.Thread(target=self._capture_worker, daemon=True, name="RealSenseGrabber")
        self._capture_thread.start()
        logger.info("RealSense background threaded capture started.")

    def _capture_worker(self):
        """Continuously grab frames from hardware into single-slot latest-frame buffer."""
        while not self._stop_event.is_set():
            frame = self.capture_frame(timeout_ms=1000)
            if frame is not None:
                with self._frame_lock:
                    self._latest_frame = frame
                self._new_frame_event.set()
            else:
                time.sleep(0.01)

    def get_latest_frame(self, timeout_sec: float = 1.0) -> Optional[FrameData]:
        """
        Non-blocking fetch of the latest synchronized RGB-D frame.
        If threaded capture is active, returns the newest frame without queue buildup.
        """
        if not self.threaded_capture:
            return self.capture_frame(timeout_ms=int(timeout_sec * 1000))

        if self._new_frame_event.wait(timeout_sec):
            self._new_frame_event.clear()
            with self._frame_lock:
                return self._latest_frame
        return None

    def stop(self):
        """Cleanly stop the pipeline and background worker thread."""
        self._stop_event.set()
        if self._capture_thread is not None and self._capture_thread.is_alive():
            logger.info("Stopping RealSense capture worker thread...")
            self._capture_thread.join(timeout=1.5)
            self._capture_thread = None

        if self.pipeline:
            logger.info("Stopping RealSense pipeline...")
            try:
                self.pipeline.stop()
            except Exception as e:
                logger.warning(f"Error while stopping pipeline: {e}")
            finally:
                self.pipeline = None
                self.health.is_connected = False
                self.health.connection_status = "DISCONNECTED"
                self.health.is_healthy = False
                logger.info("RealSense pipeline stopped.")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
