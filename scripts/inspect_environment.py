"""
Hardware and Software Environment Inspection Utility.
Runs on Windows Development PC or NVIDIA Jetson Nano Developer Kit 4GB.

Outputs hardware capabilities, CUDA/TensorRT/cuDNN versions, library compatibility,
and actionable setup recommendations for deployment on Jetson Nano (JetPack 4.6.x).

Usage:
    python scripts/inspect_environment.py
    python scripts/inspect_environment.py --output data/benchmarks/env_report.json
"""

import os
import sys
import argparse
import json

# Ensure project root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from rover_vision.hardware.jetson_env import JetsonEnvironment


def main():
    parser = argparse.ArgumentParser(description="Inspect Rover Perception Hardware and Software Environment")
    parser.add_argument("--output", type=str, default="", help="Optional path to save JSON report")
    args = parser.parse_args()

    print("=" * 80)
    print("ROVER VISION: HARDWARE & SOFTWARE ENVIRONMENT INSPECTION")
    print("=" * 80)

    report = JetsonEnvironment.inspect()

    print(f"\n[1] PLATFORM & HOST OS:")
    print(f"  - Operating System:      {report.platform_system} ({report.platform_machine})")
    print(f"  - Python Version:        {report.python_version}")
    print(f"  - CPU Cores:             {report.cpu_cores}")
    print(f"  - Total Physical RAM:    {report.total_ram_gb:.2f} GB (Available: {report.available_ram_gb:.2f} GB)")
    print(f"  - Swap Memory:           {report.total_swap_gb:.2f} GB")

    print(f"\n[2] NVIDIA JETSON HARDWARE IDENTITY:")
    print(f"  - Is Jetson Device:      {report.is_jetson}")
    print(f"  - Device Model:          {report.jetson_model}")
    print(f"  - L4T Version:           {report.l4t_version}")
    print(f"  - JetPack Version:       {report.jetpack_version}")

    print(f"\n[3] ACCELERATION & COMPUTE STACK:")
    print(f"  - CUDA Available:        {report.cuda_available} ({report.cuda_version})")
    print(f"  - cuDNN Version:         {report.cudnn_version}")
    print(f"  - TensorRT Available:    {report.tensorrt_available} ({report.tensorrt_version})")
    print(f"  - OpenCV Version:        {report.opencv_version} (CUDA Build: {report.opencv_cuda_enabled})")
    print(f"  - ONNX Runtime:          {report.onnxruntime_version}")
    print(f"    Available Providers:   {', '.join(report.onnx_providers) if report.onnx_providers else 'None'}")

    print(f"\n[4] SENSOR INTERFACE (INTEL REALSENSE D435i):")
    print(f"  - pyrealsense2 Version:  {report.realsense_version}")
    print(f"  - Camera Connected:      {report.camera_connected}")
    print(f"  - USB Descriptor Speed:  {report.camera_usb_descriptor}")

    print(f"\n[5] DEPENDENCY AUDIT FOR JETSON NANO (JETPACK 4.6.x):")
    for dep, status in report.dependency_status.items():
        print(f"  - {dep:<15}: {status}")

    if report.recommendations:
        print(f"\n[6] ARCHITECTURAL & DEPLOYMENT RECOMMENDATIONS:")
        for i, rec in enumerate(report.recommendations, 1):
            print(f"  [{i}] {rec}")

    print("=" * 80)

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(report.to_dict(), f, indent=2)
        print(f"Report saved to: {args.output}\n")


if __name__ == "__main__":
    main()
