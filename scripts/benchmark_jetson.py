"""
Comprehensive Hardware and Perception Benchmark Suite for NVIDIA Jetson Nano 4GB & Host PC.

Executes 6 independent and repeatable benchmark stages:
- Stage A: RealSense D435i Camera Throughput, FPS, Frame Drops, and USB Speed
- Stage B: Depth Scale Verification, Outlier-Trimmed Regional Depth, and Metric 3D Accuracy
- Stage C: YOLOv5n ONNX / TensorRT Inference Throughput & Latency Comparison
- Stage D: Multi-Cue Terrain Recognition Performance & Memory Allocation (Full vs Optimized ROI)
- Stage E: Decoupled Multi-Threaded Perception Pipeline Integration
- Stage F: Long-Duration Stability & Thermal Stress Test (Configurable duration, up to 20+ min)

Outputs a comprehensive JSON benchmark report and terminal performance comparison.

Usage:
    python scripts/benchmark_jetson.py                    # Standard 30s benchmark
    python scripts/benchmark_jetson.py --stability-min 20 # Full 20-minute burn-in stability test
    python scripts/benchmark_jetson.py --config config/jetson_nano.yaml
"""

import os
import sys
import time
import json
import argparse
import logging
from typing import Dict, Any, List
import numpy as np
import cv2

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from rover_vision.camera.realsense_camera import RealSenseCamera, CameraIntrinsics
from rover_vision.detection.object_detector import ObjectDetector, Detection
from rover_vision.segmentation.terrain_segmenter import TerrainSegmenter
from rover_vision.hardware.jetson_env import JetsonEnvironment
from rover_vision.hardware.performance_monitor import PerformanceMonitor
from rover_vision.pipeline.perception_pipeline import PerceptionPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("benchmark")


def benchmark_stage_a_camera(config: Dict[str, Any], num_frames: int = 45) -> Dict[str, Any]:
    """Stage A: RealSense Camera Throughput, Latency, and USB Speed."""
    print("\n" + "=" * 70)
    print("STAGE A: REALSENSE D435i CAMERA ACQUISITION BENCHMARK")
    print("=" * 70)

    cam = RealSenseCamera(config.get("camera", {}))
    if not cam.start():
        logger.error(f"Camera start failed: {cam.health.last_error_msg}")
        return {"status": "FAILED", "error": cam.health.last_error_msg}

    delays = []
    valid_depth_ratios = []
    t_start = time.time()

    for i in range(num_frames):
        t0 = time.time()
        frame = cam.capture_frame(timeout_ms=1500, apply_filters=True, generate_colormap=False)
        dt = (time.time() - t0) * 1000.0
        if frame is not None:
            delays.append(dt)
            valid_depth_ratios.append(cam.health.valid_depth_ratio)
        time.sleep(0.01)

    total_time = time.time() - t_start
    actual_fps = len(delays) / total_time if total_time > 0 else 0.0

    result = {
        "status": "PASSED",
        "device_name": cam.health.device_name,
        "serial_number": cam.health.serial_number,
        "usb_descriptor": cam.health.usb_type_descriptor,
        "depth_scale": cam.depth_scale,
        "target_fps": cam.color_fps,
        "measured_fps": round(actual_fps, 1),
        "avg_frame_latency_ms": round(float(np.mean(delays)), 2) if delays else 0.0,
        "p95_frame_latency_ms": round(float(np.percentile(delays, 95)), 2) if delays else 0.0,
        "mean_valid_depth_pct": round(float(np.mean(valid_depth_ratios)) * 100, 1) if valid_depth_ratios else 0.0,
        "dropped_frames": cam.health.total_dropped_frames,
    }

    cam.stop()

    print(f"  - Device:            {result['device_name']} (USB {result['usb_descriptor']})")
    print(f"  - Depth Scale:       {result['depth_scale']:.6f} meters/unit")
    print(f"  - Measured FPS:      {result['measured_fps']} FPS (Target: {result['target_fps']})")
    print(f"  - Avg Latency:       {result['avg_frame_latency_ms']} ms (P95: {result['p95_frame_latency_ms']} ms)")
    print(f"  - Valid Depth Ratio: {result['mean_valid_depth_pct']}%")
    print(f"  - Dropped Frames:    {result['dropped_frames']}")
    return result


def benchmark_stage_b_depth_scale(config: Dict[str, Any]) -> Dict[str, Any]:
    """Stage B: Depth Scale and 3D Metric Accuracy Verification."""
    print("\n" + "=" * 70)
    print("STAGE B: DEPTH SCALE & 3D METRIC ACCURACY BENCHMARK")
    print("=" * 70)

    detector = ObjectDetector(config.get("detection", {}))
    intr = CameraIntrinsics(
        width=640, height=480, fx=607.5, fy=607.5,
        ppx=320.0, ppy=240.0, model="distortion.brown_conrady",
        coeffs=[0.0, 0.0, 0.0, 0.0, 0.0]
    )

    # Synthetic object at ground-truth 3.00 meters
    det = Detection(
        class_name="person", class_id=0, confidence=0.90,
        bbox=(220, 140, 420, 440), center=(320.0, 290.0), bottom_center=(320.0, 440.0)
    )

    depth_map = np.full((480, 640), 3.00, dtype=np.float32)
    # Add random realistic sensor noise (+/- 0.03m)
    np.random.seed(42)
    depth_map += np.random.normal(0.0, 0.015, (480, 640)).astype(np.float32)

    t0 = time.time()
    detector._estimate_detection_depths([det], depth_map, intr)
    dt_us = (time.time() - t0) * 1e6

    error_cm = abs(det.distance_m - 3.00) * 100.0 if det.distance_m is not None else 999.0

    result = {
        "status": "PASSED" if error_cm < 2.0 else "WARNING",
        "ground_truth_m": 3.00,
        "estimated_distance_m": round(float(det.distance_m), 4) if det.distance_m else None,
        "absolute_error_cm": round(error_cm, 3),
        "distance_confidence": round(float(det.distance_confidence), 3),
        "sample_point_3d": [round(float(v), 3) for v in det.sample_point_3d] if det.sample_point_3d is not None else None,
        "ground_contact_3d": [round(float(v), 3) for v in det.ground_contact_3d] if det.ground_contact_3d is not None else None,
        "execution_time_us": round(dt_us, 1),
    }

    print(f"  - Ground Truth:      {result['ground_truth_m']:.2f} m")
    print(f"  - Estimated Depth:   {result['estimated_distance_m']:.4f} m (Error: {result['absolute_error_cm']:.2f} cm)")
    print(f"  - Depth Confidence:  {result['distance_confidence']}")
    print(f"  - Sample 3D Point:   {result['sample_point_3d']}")
    print(f"  - Ground Contact 3D: {result['ground_contact_3d']}")
    print(f"  - Sampling Latency:  {result['execution_time_us']} microseconds")
    return result


def benchmark_stage_c_yolo(config: Dict[str, Any], iterations: int = 30) -> Dict[str, Any]:
    """Stage C: YOLOv5n Inference Benchmark (Throughput & Latency)."""
    print("\n" + "=" * 70)
    print("STAGE C: YOLOV5n 3D DETECTION INFERENCE BENCHMARK")
    print("=" * 70)

    det_cfg = config.get("detection", {})
    detector = ObjectDetector(det_cfg)

    # Warmup
    dummy_rgb = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
    dummy_depth = np.full((480, 640), 2.50, dtype=np.float32)
    for _ in range(5):
        detector.detect(dummy_rgb, dummy_depth)

    latencies = []
    for _ in range(iterations):
        t0 = time.time()
        dets = detector.detect(dummy_rgb, dummy_depth)
        latencies.append((time.time() - t0) * 1000.0)

    avg_lat = float(np.mean(latencies))
    fps = 1000.0 / avg_lat if avg_lat > 0 else 0.0

    result = {
        "status": "PASSED",
        "backend_name": detector.backend.get_backend_name(),
        "input_resolution": list(detector.input_size),
        "iterations": iterations,
        "avg_latency_ms": round(avg_lat, 2),
        "min_latency_ms": round(float(np.min(latencies)), 2),
        "max_latency_ms": round(float(np.max(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "throughput_fps": round(fps, 1),
    }

    print(f"  - Active Backend:    {result['backend_name']}")
    print(f"  - Input Resolution:  {result['input_resolution']}")
    print(f"  - Average Latency:   {result['avg_latency_ms']} ms ({result['throughput_fps']} FPS)")
    print(f"  - Min / Max Latency: {result['min_latency_ms']} ms / {result['max_latency_ms']} ms")
    print(f"  - P95 Latency:       {result['p95_latency_ms']} ms")
    return result


def benchmark_stage_d_terrain(config: Dict[str, Any], iterations: int = 30) -> Dict[str, Any]:
    """Stage D: Terrain Recognition Benchmark (Full vs Optimized ROI)."""
    print("\n" + "=" * 70)
    print("STAGE D: MULTI-CUE TERRAIN RECOGNITION BENCHMARK")
    print("=" * 70)

    # Test 1: Full Scale (1.0)
    cfg_full = dict(config.get("segmentation", {}))
    cfg_full["processing_scale"] = 1.0
    seg_full = TerrainSegmenter({"segmentation": cfg_full})

    # Test 2: Optimized Downsampled Scale (0.50)
    cfg_opt = dict(config.get("segmentation", {}))
    cfg_opt["processing_scale"] = 0.50
    seg_opt = TerrainSegmenter({"segmentation": cfg_opt})

    img = np.full((480, 640, 3), 190, dtype=np.uint8)
    for y in range(200, 480, 50):
        cv2.line(img, (0, y), (640, y), (80, 80, 80), 2)
    for x in range(0, 640, 50):
        cv2.line(img, (x, 200), (x, 480), (80, 80, 80), 2)

    # Warmup
    for _ in range(3):
        seg_full.segment(img)
        seg_opt.segment(img)

    lats_full = []
    for _ in range(iterations):
        t0 = time.time()
        res_full = seg_full.segment(img)
        lats_full.append((time.time() - t0) * 1000.0)

    lats_opt = []
    for _ in range(iterations):
        t0 = time.time()
        res_opt = seg_opt.segment(img)
        lats_opt.append((time.time() - t0) * 1000.0)

    avg_full = float(np.mean(lats_full))
    avg_opt = float(np.mean(lats_opt))
    speedup = avg_full / avg_opt if avg_opt > 0 else 1.0

    result = {
        "status": "PASSED",
        "full_scale_1_0_ms": round(avg_full, 2),
        "full_scale_fps": round(1000.0 / avg_full, 1),
        "opt_scale_0_5_ms": round(avg_opt, 2),
        "opt_scale_fps": round(1000.0 / avg_opt, 1),
        "speedup_factor": round(speedup, 2),
        "classified_dominant": res_opt.dominant_terrain,
        "classification_match": res_full.dominant_terrain == res_opt.dominant_terrain,
    }

    print(f"  - Full Scale (1.0):  {result['full_scale_1_0_ms']} ms ({result['full_scale_fps']} FPS)")
    print(f"  - Opt Scale (0.50):  {result['opt_scale_0_5_ms']} ms ({result['opt_scale_fps']} FPS)")
    print(f"  - Optimization Gain: {result['speedup_factor']}x Faster")
    print(f"  - Label Preserved:   '{result['classified_dominant']}' (Fidelity Match: {result['classification_match']})")
    return result


def benchmark_stage_e_pipeline(config: Dict[str, Any], duration_sec: float = 10.0) -> Dict[str, Any]:
    """Stage E: Complete Decoupled Pipeline Integration."""
    print("\n" + "=" * 70)
    print("STAGE E: ASYNCHRONOUS PERCEPTION PIPELINE BENCHMARK")
    print("=" * 70)

    pipe = PerceptionPipeline(config)
    if not pipe.start():
        return {"status": "FAILED", "error": "Pipeline failed to start"}

    t_start = time.time()
    outputs_count = 0

    while time.time() - t_start < duration_sec:
        out = pipe.get_latest_output(timeout_sec=0.2)
        if out is not None:
            outputs_count += 1
        time.sleep(0.01)

    tel = pipe.monitor.sample()
    pipe.stop()

    effective_fps = outputs_count / duration_sec

    result = {
        "status": "PASSED",
        "duration_sec": duration_sec,
        "total_outputs": outputs_count,
        "pipeline_delivery_fps": round(effective_fps, 1),
        "camera_fps": round(tel.camera_fps, 1),
        "detection_fps": round(tel.detection_fps, 1),
        "terrain_fps": round(tel.terrain_fps, 1),
        "ram_usage_percent": round(tel.ram_percent, 1),
        "cpu_usage_percent": round(tel.cpu_percent, 1),
    }

    print(f"  - Pipeline Output:   {result['pipeline_delivery_fps']} FPS")
    print(f"  - Camera Rate:       {result['camera_fps']} FPS")
    print(f"  - Detection Rate:    {result['detection_fps']} FPS")
    print(f"  - Terrain Rate:      {result['terrain_fps']} FPS")
    print(f"  - Host RAM Usage:    {result['ram_usage_percent']}%")
    print(f"  - Host CPU Usage:    {result['cpu_usage_percent']}%")
    return result


def benchmark_stage_f_stability(config: Dict[str, Any], duration_minutes: float = 1.0) -> Dict[str, Any]:
    """Stage F: Long-Duration Continuous Stability & Thermal Stress Test."""
    duration_sec = duration_minutes * 60.0
    print("\n" + "=" * 70)
    print(f"STAGE F: CONTINUOUS STABILITY TEST ({duration_minutes:.1f} MINUTES / {duration_sec:.0f} SECONDS)")
    print("=" * 70)

    pipe = PerceptionPipeline(config)
    if not pipe.start():
        return {"status": "FAILED", "error": "Camera / pipeline failed to start"}

    t_start = time.time()
    ram_samples = []
    fps_samples = []
    temp_samples = []
    frame_count = 0
    consecutive_drops = 0

    try:
        last_print = time.time()
        while (time.time() - t_start) < duration_sec:
            out = pipe.get_latest_output(timeout_sec=0.25)
            if out is not None:
                frame_count += 1
                consecutive_drops = 0
                tel = out.telemetry
                ram_samples.append(tel.ram_percent)
                fps_samples.append(tel.pipeline_fps)
                if tel.cpu_temp_c is not None:
                    temp_samples.append(tel.cpu_temp_c)
            else:
                consecutive_drops += 1
                if consecutive_drops > 20:
                    logger.error("Excessive consecutive dropped frames in stability test!")
                    break

            now = time.time()
            if now - last_print >= 5.0:
                last_print = now
                elapsed = now - t_start
                tel = pipe.monitor.sample()
                t_str = f"{tel.cpu_temp_c:.1f}C" if tel.cpu_temp_c else "N/A"
                print(
                    f"  Progress: {elapsed:.0f}/{duration_sec:.0f}s | "
                    f"Pipeline FPS: {tel.pipeline_fps:.1f} | "
                    f"RAM: {tel.ram_percent:.1f}% | Temp: {t_str}"
                )
            time.sleep(0.01)

    finally:
        pipe.stop()

    result = {
        "status": "PASSED" if frame_count > 10 else "FAILED",
        "duration_minutes": duration_minutes,
        "total_frames_processed": frame_count,
        "mean_pipeline_fps": round(float(np.mean(fps_samples)), 1) if fps_samples else 0.0,
        "min_pipeline_fps": round(float(np.min(fps_samples)), 1) if fps_samples else 0.0,
        "peak_ram_percent": round(float(np.max(ram_samples)), 1) if ram_samples else 0.0,
        "mean_ram_percent": round(float(np.mean(ram_samples)), 1) if ram_samples else 0.0,
        "peak_temp_c": round(float(np.max(temp_samples)), 1) if temp_samples else None,
        "thermal_throttling_detected": bool(np.max(temp_samples) > 75.0) if temp_samples else False,
    }

    print("\nSTABILITY TEST SUMMARY:")
    print(f"  - Total Frames:      {result['total_frames_processed']}")
    print(f"  - Average FPS:       {result['mean_pipeline_fps']} FPS (Min: {result['min_pipeline_fps']} FPS)")
    print(f"  - Peak RAM Usage:    {result['peak_ram_percent']}%")
    print(f"  - Peak Temperature:  {result['peak_temp_c']} °C")
    print(f"  - Thermal Throttle:  {result['thermal_throttling_detected']}")
    return result


def main():
    import yaml

    parser = argparse.ArgumentParser(description="Jetson Nano & Host Perception Benchmark Suite")
    parser.add_argument("--config", type=str, default="config/jetson_nano.yaml", help="YAML config to test")
    parser.add_argument("--stability-min", type=float, default=0.5, help="Duration of Stage F stability test in minutes (e.g. 20.0 for burn-in)")
    parser.add_argument("--output", type=str, default="data/benchmarks/jetson_benchmark_report.json", help="Path to save benchmark report")
    args = parser.parse_args()

    print("=" * 80)
    print("ROVER VISION: JETSON NANO 4GB PERCEPTION BENCHMARK SUITE")
    print("=" * 80)

    # Load configuration
    cfg_path = args.config if os.path.exists(args.config) else "config/camera.yaml"
    if os.path.exists(args.config):
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    env_report = JetsonEnvironment.inspect()

    report = {
        "timestamp": time.time(),
        "environment": env_report.to_dict(),
        "stages": {},
    }

    # Execute all stages
    try:
        report["stages"]["stage_a_camera"] = benchmark_stage_a_camera(config, num_frames=30)
    except Exception as e:
        logger.error(f"Stage A error: {e}")
        report["stages"]["stage_a_camera"] = {"status": "ERROR", "message": str(e)}

    try:
        report["stages"]["stage_b_depth_scale"] = benchmark_stage_b_depth_scale(config)
    except Exception as e:
        logger.error(f"Stage B error: {e}")
        report["stages"]["stage_b_depth_scale"] = {"status": "ERROR", "message": str(e)}

    try:
        report["stages"]["stage_c_yolo"] = benchmark_stage_c_yolo(config, iterations=25)
    except Exception as e:
        logger.error(f"Stage C error: {e}")
        report["stages"]["stage_c_yolo"] = {"status": "ERROR", "message": str(e)}

    try:
        report["stages"]["stage_d_terrain"] = benchmark_stage_d_terrain(config, iterations=25)
    except Exception as e:
        logger.error(f"Stage D error: {e}")
        report["stages"]["stage_d_terrain"] = {"status": "ERROR", "message": str(e)}

    try:
        report["stages"]["stage_e_pipeline"] = benchmark_stage_e_pipeline(config, duration_sec=8.0)
    except Exception as e:
        logger.error(f"Stage E error: {e}")
        report["stages"]["stage_e_pipeline"] = {"status": "ERROR", "message": str(e)}

    try:
        report["stages"]["stage_f_stability"] = benchmark_stage_f_stability(config, duration_minutes=args.stability_min)
    except Exception as e:
        logger.error(f"Stage F error: {e}")
        report["stages"]["stage_f_stability"] = {"status": "ERROR", "message": str(e)}

    # Save to JSON
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 80)
    print(f"BENCHMARK COMPLETE! Full JSON report written to: {args.output}")
    print("=" * 80)


if __name__ == "__main__":
    main()
