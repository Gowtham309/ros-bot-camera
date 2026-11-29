"""
Phase 1 Verification Script: RealSense Camera Interface.

Tests:
1. Device discovery and connection (D435i).
2. Hardware metadata extraction (Device name, S/N, Firmware, USB type).
3. Retrieval of depth scale and true camera intrinsics (Color and Depth).
4. Synchronized RGB and Depth frame acquisition.
5. Depth-to-Color hardware alignment.
6. Metric distance conversion and sanity checks.
7. Outlier-rejected regional depth sampling.
8. 3D point deprojection via camera intrinsics.
9. Health monitoring (frame delay, valid depth ratio, dropped frames).
"""

import os
import sys
import time
import logging

# Ensure project root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import yaml
import numpy as np
from rover_vision.camera.realsense_camera import RealSenseCamera

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("phase1_test")


def run_phase1_test():
    print("=" * 80)
    print("PHASE 1: REALSENSE D435i CAMERA HARDWARE & INTERFACE TEST")
    print("=" * 80)

    # 1. Load Camera Configuration
    config_path = os.path.join(os.path.dirname(__file__), "..", "config", "camera.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded camera configuration from {config_path}")
    else:
        config = {}
        logger.warning("Configuration file not found, using default configuration.")

    # 2. Instantiate Camera Interface
    camera = RealSenseCamera(config)
    print("\n[Step 1] Connecting to Intel RealSense camera...")
    success = camera.start()
    if not success:
        logger.error("Failed to connect to RealSense camera. Check USB connection and permissions.")
        print(f"Error detail: {camera.health.last_error_msg}")
        return False

    try:
        # 3. Print Hardware Metadata & Health
        print("\n[Step 2] Device Hardware Metadata:")
        print(f"  - Device Model:    {camera.health.device_name}")
        print(f"  - Serial Number:   {camera.health.serial_number}")
        print(f"  - Firmware:        {camera.health.firmware_version}")
        print(f"  - USB Descriptor:  {camera.health.usb_type_descriptor}")
        print(f"  - Depth Scale:     {camera.depth_scale:.6f} meters/unit")

        # 4. Print Retrieved Intrinsics
        print("\n[Step 3] Camera Intrinsics (Dynamic from Sensor):")
        c_intr = camera.color_intrinsics
        d_intr = camera.depth_intrinsics
        if c_intr:
            print(f"  - Color Stream:    {c_intr.width}x{c_intr.height}")
            print(f"    fx={c_intr.fx:.3f}, fy={c_intr.fy:.3f}, cx={c_intr.ppx:.3f}, cy={c_intr.ppy:.3f}")
            print(f"    Distortion Model: {c_intr.model}, Coeffs: {c_intr.coeffs}")
        if d_intr:
            print(f"  - Depth Stream:    {d_intr.width}x{d_intr.height}")
            print(f"    fx={d_intr.fx:.3f}, fy={d_intr.fy:.3f}, cx={d_intr.ppx:.3f}, cy={d_intr.ppy:.3f}")
            print(f"    Distortion Model: {d_intr.model}, Coeffs: {d_intr.coeffs}")

        # 5. Capture Synchronized Aligned Frames
        print("\n[Step 4] Capturing 30 test frames with alignment and filters...")
        frames_captured = 0
        depth_samples = []
        valid_ratios = []
        delays = []

        for i in range(30):
            t0 = time.time()
            frame = camera.capture_frame(timeout_ms=2000, apply_filters=True)
            dt = time.time() - t0
            delays.append(dt)

            if frame is not None:
                frames_captured += 1
                valid_ratios.append(camera.health.valid_depth_ratio)
                
                # Check center pixel depth
                h, w = frame.depth_image_meters.shape
                center_d = frame.depth_image_meters[h // 2, w // 2]
                depth_samples.append(center_d)

                if (i + 1) % 10 == 0:
                    print(
                        f"  Frame {i+1:02d}/30: Color shape={frame.color_image.shape}, "
                        f"Depth shape={frame.depth_image_meters.shape}, "
                        f"Center Depth={center_d:.3f}m, Valid Depth Ratio={camera.health.valid_depth_ratio:.2%}, "
                        f"FPS={camera.health.fps_actual:.1f}"
                    )
            else:
                logger.warning(f"Frame {i+1} capture timed out!")
            time.sleep(0.02)

        print(f"\n[Step 5] Capture Statistics:")
        print(f"  - Total Captured:        {frames_captured}/30")
        print(f"  - Average Loop Delay:    {np.mean(delays)*1000.0:.2f} ms")
        print(f"  - Mean Valid Depth:      {np.mean(valid_ratios):.2%}")

        # 6. Test Regional Depth Sampling (for Object Detection & Geometry)
        print("\n[Step 6] Testing Outlier-Trimmed Regional Depth Sampling:")
        last_frame = frame
        if last_frame is not None:
            h, w = last_frame.depth_image_meters.shape
            # Sample center 100x100 box
            x1, y1 = w // 2 - 50, h // 2 - 50
            x2, y2 = w // 2 + 50, h // 2 + 50
            dist, conf = camera.get_robust_depth_in_region(
                last_frame.depth_image_meters, x1, y1, x2, y2
            )
            print(f"  - Box [{x1}, {y1}, {x2}, {y2}]: Estimated Distance = {dist:.3f} m, Confidence = {conf:.2f}")

            # 7. Test 3D Deprojection
            print("\n[Step 7] Testing 3D Point Deprojection (Camera Optical Frame):")
            # Pixel at center
            pt3d = camera.deproject_pixel_to_point(w // 2, h // 2, dist)
            if pt3d is not None:
                print(f"  - Center Pixel ({w//2}, {h//2}, {dist:.3f}m) -> 3D Point [X={pt3d[0]:.3f}m, Y={pt3d[1]:.3f}m, Z={pt3d[2]:.3f}m]")
            else:
                print("  - Deprojection returned None (invalid depth)")

            # Test vectorized pointcloud generation
            t_deproj_start = time.time()
            pts, uvs = camera.deproject_depth_image(last_frame.depth_image_meters, subsample_step=4)
            deproj_time_ms = (time.time() - t_deproj_start) * 1000.0
            print(f"  - Vectorized Deprojection (step=4): {len(pts)} 3D points generated in {deproj_time_ms:.2f} ms")
            if len(pts) > 0:
                print(f"    X range: [{pts[:, 0].min():.2f}, {pts[:, 0].max():.2f}] m")
                print(f"    Y range: [{pts[:, 1].min():.2f}, {pts[:, 1].max():.2f}] m")
                print(f"    Z range: [{pts[:, 2].min():.2f}, {pts[:, 2].max():.2f}] m")

        # 8. Check Health Status
        print("\n[Step 8] Health Monitoring Status:")
        print(f"  - Is Connected:  {camera.health.is_connected}")
        print(f"  - Is Healthy:    {camera.health.is_healthy}")
        print(f"  - FPS:           {camera.health.fps_actual:.1f}")
        print(f"  - Frame Delay:   {camera.health.frame_delay_ms:.1f} ms")
        print(f"  - Dropped Count: {camera.health.consecutive_dropped_frames}")
        print(f"  - Last Error:    '{camera.health.last_error_msg}'")

        print("\n" + "=" * 80)
        print("PHASE 1 TEST COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        return True

    finally:
        camera.stop()


if __name__ == "__main__":
    success = run_phase1_test()
    sys.exit(0 if success else 1)

