"""
Modular Object Detection Module for Rover Perception.

Features:
- Prioritized Multi-Backend Inference:
  1. Native TensorRT FP16 Engine (.engine) for Jetson Nano / Orin.
  2. ONNX Runtime with CUDA Execution Provider.
  3. ONNX Runtime with CPU Execution Provider fallback.
- Target class filtering for rover navigation.
- Outlier-trimmed regional depth sampling at the lower-central region of each detection.
- Precise 3D metric coordinate estimation:
  - sample_point_3d: Exact physical 3D point of the depth-sampling window.
  - ground_contact_3d: 3D projection at bottom-center ground contact line.
  - point_3d: Default 3D point for navigation obstacle avoidance.
- Distance confidence calculation and strict rejection of unreliable depth measurements (no false zeros).
- Integrated optional lightweight object tracking with temporal smoothing and persistent track IDs.
"""

import os
import time
import logging
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import cv2
import onnxruntime as ort

from ..camera.realsense_camera import CameraIntrinsics
from .backend_engine import create_detector_backend, InferenceBackend, OnnxRuntimeBackend
from .tracker import LightweightTracker

logger = logging.getLogger("rover_vision.detection")

# Standard COCO 80 Class Names
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]


@dataclass
class Detection:
    """Structure for an object detection with 3D spatial properties."""
    class_name: str
    class_id: int
    confidence: float
    bbox: Tuple[int, int, int, int]                   # [x1, y1, x2, y2] in pixels
    center: Tuple[float, float]                       # (u_c, v_c)
    bottom_center: Tuple[float, float]                # (u_bc, v_bc) ground contact proxy
    distance_m: Optional[float] = None                # Axial depth Z in meters (orthogonal to camera plane)
    range_m: Optional[float] = None                   # Euclidean distance R = sqrt(X^2 + Y^2 + Z^2)
    point_3d: Optional[np.ndarray] = None             # [X, Y, Z] in meters (camera optical frame)
    sample_point_3d: Optional[np.ndarray] = None      # Exact 3D point of the depth-sampled window
    ground_contact_3d: Optional[np.ndarray] = None    # 3D point at the bottom-center ground contact line
    sample_center: Tuple[float, float] = (0.0, 0.0)   # (u_sample, v_sample) pixel center of depth window
    distance_confidence: float = 0.0                  # Confidence score [0.0 - 1.0]
    is_distance_valid: bool = False
    depth_sample_box: Optional[Tuple[int, int, int, int]] = None  # [sx1, sy1, sx2, sy2]
    rejection_reason: str = ""
    track_id: Optional[int] = None                    # Persistent track ID assigned by LightweightTracker

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class_name": self.class_name,
            "class_id": self.class_id,
            "track_id": self.track_id,
            "confidence": round(float(self.confidence), 3),
            "bbox": [int(v) for v in self.bbox],
            "center": [round(float(v), 1) for v in self.center],
            "bottom_center": [round(float(v), 1) for v in self.bottom_center],
            "sample_center": [round(float(v), 1) for v in self.sample_center],
            "axial_depth_m": round(float(self.distance_m), 3) if self.distance_m is not None else None,
            "euclidean_range_m": round(float(self.range_m), 3) if self.range_m is not None else None,
            "distance_m": round(float(self.distance_m), 3) if self.distance_m is not None else None,
            "point_3d": [round(float(v), 3) for v in self.point_3d] if self.point_3d is not None else None,
            "sample_point_3d": [round(float(v), 3) for v in self.sample_point_3d] if self.sample_point_3d is not None else None,
            "ground_contact_3d": [round(float(v), 3) for v in self.ground_contact_3d] if self.ground_contact_3d is not None else None,
            "distance_confidence": round(float(self.distance_confidence), 3),
            "is_distance_valid": self.is_distance_valid,
            "rejection_reason": self.rejection_reason,
        }


class ObjectDetector:
    """
    Lightweight, modular YOLO detector with 3D metric depth estimation.
    Supports TensorRT, ONNX Runtime CUDA, and ONNX Runtime CPU.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        det_cfg = self.config.get("detection", {})

        self.weights_path = det_cfg.get("weights", "models/detection/yolov5n.onnx")
        self.conf_thresh = float(det_cfg.get("confidence_threshold", 0.35))
        self.iou_thresh = float(det_cfg.get("iou_threshold", 0.45))
        self.input_size = tuple(det_cfg.get("input_size", [640, 640]))
        self.device = det_cfg.get("device", "auto").lower()

        # Target class filtering
        target_list = det_cfg.get("target_classes", [])
        self.target_classes = set(target_list) if target_list else None

        # Depth sampling parameters
        depth_cfg = det_cfg.get("depth_sampling", {})
        self.x_min_ratio = float(depth_cfg.get("x_min_ratio", 0.35))
        self.x_max_ratio = float(depth_cfg.get("x_max_ratio", 0.65))
        self.y_min_ratio = float(depth_cfg.get("y_min_ratio", 0.55))
        self.y_max_ratio = float(depth_cfg.get("y_max_ratio", 0.85))
        self.min_valid_samples = int(depth_cfg.get("min_valid_samples", 12))
        self.percentile_low = float(depth_cfg.get("percentile_low", 15.0))
        self.percentile_high = float(depth_cfg.get("percentile_high", 85.0))
        self.min_valid_dist = float(depth_cfg.get("min_valid_distance_m", 0.20))
        self.max_valid_dist = float(depth_cfg.get("max_valid_distance_m", 8.0))
        self.min_dist_conf = float(depth_cfg.get("min_distance_confidence", 0.30))

        # Tracking configuration
        track_cfg = det_cfg.get("tracking", {})
        self.enable_tracking = bool(track_cfg.get("enable", True))
        self.tracker = LightweightTracker(
            iou_threshold=float(track_cfg.get("iou_threshold", 0.30)),
            max_age_frames=int(track_cfg.get("max_age_frames", 6)),
            smooth_alpha=float(track_cfg.get("smooth_alpha", 0.65)),
        )

        # Initialize Backend Engine (TensorRT -> CUDA -> CPU)
        self.backend: Optional[InferenceBackend] = None
        self.session = None  # Backward compatibility reference for unit tests
        self.input_name = "images"
        self.input_dtype = np.float32
        self.output_names = ["output0"]
        self._init_backend()

    def _init_backend(self):
        """Configure execution providers and build inference backend."""
        self.backend = create_detector_backend(self.weights_path, device=self.device)

        if isinstance(self.backend, OnnxRuntimeBackend):
            self.session = self.backend.session
            self.input_name = self.backend.input_name
            self.input_dtype = np.float16 if "float16" in self.backend.input_type else np.float32
            self.output_names = self.backend.output_names
        else:
            self.session = self.backend
            self.input_name = "images"
            self.input_dtype = np.float32

        logger.info(f"Detector initialized with backend: {self.backend.get_backend_name()}")

    def _letterbox(self, img: np.ndarray, new_shape: Tuple[int, int] = (640, 640), color: Tuple[int, int, int] = (114, 114, 114)):
        """
        Resize and pad image while meeting stride-multiple constraints.
        Returns padded image, scale ratio (gain), and padding offsets (dx, dy).
        """
        shape = img.shape[:2]  # [height, width]
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

        new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        dw /= 2
        dh /= 2

        if shape[::-1] != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return img, r, (dw, dh)

    def detect(
        self,
        color_image: np.ndarray,
        depth_meters: Optional[np.ndarray] = None,
        intrinsics: Optional[CameraIntrinsics] = None,
        depth_scale: float = 0.001,
    ) -> List[Detection]:
        """
        Run inference on RGB image and fuse with metric depth map.
        Returns a list of Detection objects.
        """
        orig_h, orig_w = color_image.shape[:2]

        # Convert uint16 depth to float32 meters if raw depth was passed
        if depth_meters is not None and depth_meters.dtype == np.uint16:
            depth_map_m = depth_meters.astype(np.float32) * float(depth_scale)
        else:
            depth_map_m = depth_meters

        # Preprocessing: letterbox resize & normalize
        lb_img, ratio, (pad_w, pad_h) = self._letterbox(color_image, self.input_size)
        input_tensor = cv2.cvtColor(lb_img, cv2.COLOR_BGR2RGB)
        input_tensor = input_tensor.transpose((2, 0, 1)).astype(self.input_dtype) / 255.0
        input_tensor = np.expand_dims(input_tensor, axis=0)  # Shape: (1, 3, H, W)

        # Run model inference via backend
        raw_preds = self.backend.infer(input_tensor)
        raw_preds = raw_preds.astype(np.float32)

        # Parse outputs (handles both YOLOv5 and YOLOv8 output layouts)
        detections = self._postprocess(raw_preds, orig_w, orig_h, ratio, pad_w, pad_h)

        # Depth fusion & 3D coordinate estimation
        if depth_map_m is not None:
            self._estimate_detection_depths(detections, depth_map_m, intrinsics)

        # Apply lightweight temporal tracking if enabled
        if self.enable_tracking:
            detections = self.tracker.update(detections)

        return detections

    def _postprocess(
        self,
        preds: np.ndarray,
        orig_w: int,
        orig_h: int,
        ratio: float,
        pad_w: float,
        pad_h: float,
    ) -> List[Detection]:
        """Convert raw tensor outputs to bounding boxes, filter classes, and apply NMS."""
        preds = np.squeeze(preds)

        # Detect layout: YOLOv8 has shape (84, 8400), YOLOv5 has shape (25200, 85)
        if preds.shape[0] < preds.shape[1]:
            # YOLOv8 layout: transpose to (8400, 84)
            preds = preds.T
            boxes = preds[:, :4]  # cx, cy, w, h
            scores = preds[:, 4:]  # class probabilities
            class_ids = np.argmax(scores, axis=1)
            confidences = np.max(scores, axis=1)
        else:
            # YOLOv5 layout: (25200, 85) [cx, cy, w, h, obj_conf, class_scores...]
            boxes = preds[:, :4]
            obj_conf = preds[:, 4]
            class_scores = preds[:, 5:]
            class_ids = np.argmax(class_scores, axis=1)
            confidences = obj_conf * np.max(class_scores, axis=1)

        # Confidence filtering
        mask = confidences > self.conf_thresh
        boxes = boxes[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        if len(boxes) == 0:
            return []

        # Convert [cx, cy, w, h] to [x1, y1, x2, y2] and rescale to original image
        boxes_xyxy = []
        for box in boxes:
            cx, cy, w, h = box
            # Reverse letterbox padding and scale
            x1 = (cx - w / 2 - pad_w) / ratio
            y1 = (cy - h / 2 - pad_h) / ratio
            x2 = (cx + w / 2 - pad_w) / ratio
            y2 = (cy + h / 2 - pad_h) / ratio

            # Clip to image boundaries
            x1 = max(0, min(orig_w - 1, x1))
            y1 = max(0, min(orig_h - 1, y1))
            x2 = max(0, min(orig_w - 1, x2))
            y2 = max(0, min(orig_h - 1, y2))
            boxes_xyxy.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])  # [x, y, w, h] for NMS

        # OpenCV Non-Maximum Suppression (NMS)
        indices = cv2.dnn.NMSBoxes(boxes_xyxy, confidences.tolist(), self.conf_thresh, self.iou_thresh)

        detections = []
        if len(indices) > 0:
            for i in indices.flatten():
                cid = int(class_ids[i])
                cname = COCO_CLASSES[cid] if cid < len(COCO_CLASSES) else f"class_{cid}"

                # Filter target classes if specified
                if self.target_classes and cname not in self.target_classes:
                    continue

                bx, by, bw, bh = boxes_xyxy[i]
                x1, y1, x2, y2 = bx, by, bx + bw, by + bh

                u_c = (x1 + x2) / 2.0
                v_c = (y1 + y2) / 2.0
                u_bc = u_c
                v_bc = float(y2)  # Ground contact proxy

                det = Detection(
                    class_name=cname,
                    class_id=cid,
                    confidence=float(confidences[i]),
                    bbox=(x1, y1, x2, y2),
                    center=(u_c, v_c),
                    bottom_center=(u_bc, v_bc),
                )
                detections.append(det)

        return detections

    def _estimate_detection_depths(
        self,
        detections: List[Detection],
        depth_meters: np.ndarray,
        intrinsics: Optional[CameraIntrinsics] = None,
    ):
        """
        Estimate metric distance using lower-central bounding-box depth sampling.
        Computes distance confidence and exact 3D points in camera optical frame.
        """
        h_img, w_img = depth_meters.shape

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            bw = x2 - x1
            bh = y2 - y1

            # Focus sampling on the lower-central region of the bounding box
            sx1 = int(x1 + bw * self.x_min_ratio)
            sx2 = int(x1 + bw * self.x_max_ratio)
            sy1 = int(y1 + bh * self.y_min_ratio)
            sy2 = int(y1 + bh * self.y_max_ratio)

            # Ensure valid bounds
            sx1 = max(0, min(w_img - 1, sx1))
            sx2 = max(0, min(w_img - 1, sx2))
            sy1 = max(0, min(h_img - 1, sy1))
            sy2 = max(0, min(h_img - 1, sy2))

            det.depth_sample_box = (sx1, sy1, sx2, sy2)
            u_sample = (sx1 + sx2) / 2.0
            v_sample = (sy1 + sy2) / 2.0
            det.sample_center = (u_sample, v_sample)

            if sx2 <= sx1 or sy2 <= sy1:
                det.is_distance_valid = False
                det.distance_m = None
                det.point_3d = None
                det.sample_point_3d = None
                det.ground_contact_3d = None
                det.range_m = None
                det.rejection_reason = "Sampling window too small"
                continue

            # Extract depth patch
            depth_roi = depth_meters[sy1:sy2, sx1:sx2]
            total_samples = depth_roi.size
            valid_samples = depth_roi[(depth_roi >= self.min_valid_dist) & (depth_roi <= self.max_valid_dist)]

            if len(valid_samples) < self.min_valid_samples:
                det.is_distance_valid = False
                det.distance_m = None
                det.point_3d = None
                det.sample_point_3d = None
                det.ground_contact_3d = None
                det.range_m = None
                det.distance_confidence = float(len(valid_samples) / max(1, total_samples))
                det.rejection_reason = f"Insufficient valid depth points ({len(valid_samples)} < {self.min_valid_samples})"
                continue

            # Percentile trimming to eliminate outliers (e.g. background bleed)
            p_low = np.percentile(valid_samples, self.percentile_low)
            p_high = np.percentile(valid_samples, self.percentile_high)
            trimmed = valid_samples[(valid_samples >= p_low) & (valid_samples <= p_high)]

            if len(trimmed) == 0:
                est_dist = float(np.median(valid_samples))
            else:
                est_dist = float(np.median(trimmed))

            # Quality metrics: density and consistency (standard deviation)
            density = len(valid_samples) / float(total_samples)
            std_dev = float(np.std(trimmed)) if len(trimmed) > 1 else 0.0
            consistency = max(0.0, 1.0 - (std_dev / (est_dist + 1e-4)))
            dist_conf = float(np.clip(density * 0.65 + consistency * 0.35, 0.0, 1.0))

            det.distance_confidence = dist_conf

            # Reject if confidence is below threshold
            if dist_conf < self.min_dist_conf:
                det.is_distance_valid = False
                det.distance_m = None
                det.point_3d = None
                det.sample_point_3d = None
                det.ground_contact_3d = None
                det.range_m = None
                det.rejection_reason = f"Low distance confidence ({dist_conf:.2f} < {self.min_dist_conf:.2f})"
            else:
                det.is_distance_valid = True
                det.distance_m = est_dist
                det.rejection_reason = ""

                # Calculate 3D metric coordinates using camera intrinsics
                if intrinsics is not None:
                    # 1. Exact 3D position corresponding to the depth-sample center
                    x_s = (u_sample - intrinsics.ppx) * est_dist / intrinsics.fx
                    y_s = (v_sample - intrinsics.ppy) * est_dist / intrinsics.fy
                    z_s = est_dist
                    det.sample_point_3d = np.array([x_s, y_s, z_s], dtype=np.float32)

                    # 2. 3D ground contact point (bottom-center of bounding box)
                    u_bc, v_bc = det.bottom_center
                    x_gc = (u_bc - intrinsics.ppx) * est_dist / intrinsics.fx
                    y_gc = (v_bc - intrinsics.ppy) * est_dist / intrinsics.fy
                    z_gc = est_dist
                    det.ground_contact_3d = np.array([x_gc, y_gc, z_gc], dtype=np.float32)

                    # Default point_3d is set to ground_contact_3d for backward compatibility
                    det.point_3d = det.ground_contact_3d
                    det.range_m = float(np.sqrt(x_s ** 2 + y_s ** 2 + z_s ** 2))
                else:
                    det.range_m = est_dist

    def set_parameters(
        self,
        confidence_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        target_classes: Optional[List[str]] = None,
        enable_tracking: Optional[bool] = None,
    ):
        """Update detection parameters at runtime without reloading model weights."""
        if confidence_threshold is not None:
            self.conf_thresh = float(np.clip(confidence_threshold, 0.05, 0.95))
        if iou_threshold is not None:
            self.iou_thresh = float(np.clip(iou_threshold, 0.10, 0.90))
        if target_classes is not None:
            self.target_classes = set(target_classes) if len(target_classes) > 0 else None
        if enable_tracking is not None:
            self.enable_tracking = bool(enable_tracking)

    def draw_detections(self, image: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """Render 2D bounding boxes, depth labels, and 3D position tags."""
        vis = image.copy()

        for det in detections:
            x1, y1, x2, y2 = det.bbox

            # Color scheme: Green = Valid Distance, Orange/Red = Rejected/Invalid Distance
            color = (0, 220, 0) if det.is_distance_valid else (0, 140, 255)

            # Draw object bounding box
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            # Draw bottom-center marker (ground contact proxy)
            u_bc, v_bc = int(det.bottom_center[0]), int(det.bottom_center[1])
            cv2.circle(vis, (u_bc, v_bc), 4, (0, 255, 255), -1)

            # Draw depth sampling window outline
            if det.depth_sample_box:
                sx1, sy1, sx2, sy2 = det.depth_sample_box
                cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), (255, 200, 0), 1, cv2.LINE_AA)

            # Prepare text label with Track ID if tracked
            id_prefix = f"#{det.track_id} " if det.track_id is not None else ""
            label = f"{id_prefix}{det.class_name} {det.confidence:.2f}"
            if det.is_distance_valid and det.distance_m is not None:
                dist_str = f" | {det.distance_m:.2f}m (conf:{det.distance_confidence:.2f})"
                label += dist_str
                pos_str = ""
                if det.point_3d is not None:
                    pos_str = f"[X:{det.point_3d[0]:+.2f}, Y:{det.point_3d[1]:+.2f}, Z:{det.point_3d[2]:.2f}]"
            else:
                dist_str = " | Dist: N/A"
                label += dist_str
                pos_str = f"({det.rejection_reason})" if det.rejection_reason else ""

            # Label banner
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(vis, (x1, max(0, y1 - 20)), (x1 + tw + 6, max(0, y1)), (30, 30, 30), -1)
            cv2.putText(vis, label, (x1 + 3, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

            # Position sub-tag
            if pos_str:
                cv2.putText(vis, pos_str, (x1, min(vis.shape[0] - 5, y2 + 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)

        return vis
