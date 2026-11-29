"""
Main Entry Point: Rover Vision Perception System.

Supports 3 execution modes:
1. PySide6 Desktop Workstation: Full robotics dashboard (Development PC).
2. Lightweight OpenCV Viewer (--opencv): Minimal GUI overlay (Jetson Nano local testing).
3. Headless Perception Daemon (--headless): Zero GUI overhead, maximum performance (Autonomous Rover Run).

Usage:
    python run.py                                    # Launches PySide6 Workstation (PC default)
    python run.py --config config/jetson_nano.yaml   # Uses Jetson Nano optimized configuration
    python run.py --opencv                           # Lightweight OpenCV HighGUI viewer
    python run.py --headless                         # Headless mode for rover navigation
"""

import os
import sys
import time
import argparse
import logging
import yaml

# Ensure project root is in python path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("rover_vision")


def load_configs(config_dir: str = "config", config_file: str = ""):
    """Load unified YAML config or split configuration directory."""
    if config_file and os.path.exists(config_file):
        logger.info(f"Loading unified hardware configuration: {config_file}")
        with open(config_file, "r") as f:
            return yaml.safe_load(f) or {}

    configs = {}
    for name in ["camera", "detection", "segmentation", "geometry", "traversability", "pipeline"]:
        path = os.path.join(config_dir, f"{name}.yaml")
        if os.path.exists(path):
            with open(path, "r") as f:
                configs[name] = yaml.safe_load(f)
        else:
            configs[name] = {}
    return configs


def run_qt_workstation(configs):
    """Launch the modern PySide6 Workstation GUI."""
    try:
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import Qt
        from rover_vision.gui.main_window import PerceptionWorkstationWindow
    except ImportError:
        logger.warning(
            "PySide6 is not installed in this environment (common on Jetson Nano / Ubuntu 18.04). "
            "Automatically falling back to lightweight OpenCV viewer ('--opencv')."
        )
        return run_opencv_fallback(configs)

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)

    app.setStyle("Fusion")
    window = PerceptionWorkstationWindow(configs)
    window.show()
    return app.exec()


def run_headless(configs):
    """
    Ultra-low-resource headless mode for Jetson Nano rover deployment.
    Runs the asynchronous perception pipeline with zero GUI overhead,
    logging telemetry at 1 Hz and maintaining full sensor throughput.
    """
    from rover_vision.pipeline.perception_pipeline import PerceptionPipeline

    logger.info("=" * 70)
    logger.info("STARTING HEADLESS PERCEPTION DAEMON (ZERO GUI OVERHEAD)")
    logger.info("=" * 70)

    pipeline = PerceptionPipeline(configs)
    if not pipeline.start():
        logger.error("Failed to start perception pipeline.")
        return 1

    print("\nPerception pipeline active. Press Ctrl+C to terminate...\n")
    print(f"{'FRAME':<7} | {'CAM FPS':<8} | {'DET FPS':<8} | {'TER FPS':<8} | {'OBJECTS':<8} | {'DOMINANT TERRAIN':<24} | {'RAM %':<6} | {'TEMP'}")
    print("-" * 95)

    try:
        last_log = time.time()
        while True:
            output = pipeline.get_latest_output(timeout_sec=0.2)
            now = time.time()
            if output is not None and (now - last_log >= 1.0):
                last_log = now
                tel = output.telemetry
                dom_ter = output.terrain.dominant_terrain if output.terrain else "N/A"
                temp_str = f"{tel.cpu_temp_c:.1f}C" if tel.cpu_temp_c is not None else "N/A"
                print(
                    f"{output.frame_number:<7} | {tel.camera_fps:<8.1f} | {tel.detection_fps:<8.1f} | "
                    f"{tel.terrain_fps:<8.1f} | {len(output.detections):<8} | {dom_ter:<24} | "
                    f"{tel.ram_percent:<6.1f} | {temp_str}"
                )
            time.sleep(0.02)
    except KeyboardInterrupt:
        print("\nTermination signal received.")
    finally:
        pipeline.stop()
        print("Pipeline stopped cleanly.")
    return 0


def run_opencv_fallback(configs):
    """Lightweight OpenCV HighGUI fallback loop with telemetry overlay."""
    import cv2
    from rover_vision.camera.realsense_camera import RealSenseCamera
    from rover_vision.detection.object_detector import ObjectDetector
    from rover_vision.segmentation.terrain_segmenter import TerrainSegmenter
    from rover_vision.visualization.dashboard import PerceptionDashboard

    logger.info("Starting lightweight OpenCV fallback viewer...")
    camera = RealSenseCamera(configs.get("camera", {}))
    if not camera.start():
        logger.error(f"Failed to start camera: {camera.health.last_error_msg}")
        return 1

    detector = ObjectDetector(configs.get("detection", {}))
    segmenter = TerrainSegmenter(configs.get("segmentation", {}))
    dashboard = PerceptionDashboard()

    win_name = "Rover Perception (OpenCV Viewer)"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    try:
        while True:
            frame_data = camera.capture_frame(timeout_ms=2000, apply_filters=True, generate_colormap=True)
            if frame_data is None:
                continue

            t0 = time.time()
            detections = detector.detect(
                frame_data.color_image,
                frame_data.depth_image_meters,
                frame_data.color_intrinsics,
                depth_scale=frame_data.depth_scale,
            )
            t_det = (time.time() - t0) * 1000.0

            t1 = time.time()
            terrain = segmenter.segment(frame_data.color_image, frame_data.depth_image_meters)
            t_seg = (time.time() - t1) * 1000.0

            canvas = dashboard.render(
                frame_data.color_image,
                frame_data.depth_colormap,
                frame_data.depth_image_meters,
                detections,
                terrain,
                camera.health,
                frame_data.color_intrinsics,
                {"detection": t_det, "segmentation": t_seg},
            )

            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
    finally:
        camera.stop()
        cv2.destroyAllWindows()
    return 0


def main():
    parser = argparse.ArgumentParser(description="TERRAIN VISION Perception Workstation")
    parser.add_argument("--config", type=str, default="", help="Path to single YAML config file (e.g. config/jetson_nano.yaml)")
    parser.add_argument("--config-dir", type=str, default="config", help="Directory containing config YAMLs")
    parser.add_argument("--opencv", action="store_true", help="Launch lightweight OpenCV viewer instead of PySide6 GUI")
    parser.add_argument("--headless", action="store_true", help="Run in headless daemon mode with zero GUI overhead")
    args = parser.parse_args()

    configs = load_configs(config_dir=args.config_dir, config_file=args.config)

    # If headless flag or pipeline.headless is set in config
    if args.headless or configs.get("pipeline", {}).get("headless", False):
        return run_headless(configs)
    elif args.opencv:
        return run_opencv_fallback(configs)
    else:
        return run_qt_workstation(configs)


if __name__ == "__main__":
    sys.exit(main())
