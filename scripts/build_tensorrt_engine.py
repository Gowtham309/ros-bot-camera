"""
TensorRT Engine Generator for YOLOv5n on NVIDIA Jetson Nano.

Converts `models/detection/yolov5n.onnx` into `models/detection/yolov5n_fp16.engine`
using JetPack's `trtexec` or the Python TensorRT builder API.

Preserves the original ONNX model completely intact.

Usage on Jetson Nano:
    python scripts/build_tensorrt_engine.py
    python scripts/build_tensorrt_engine.py --onnx models/detection/yolov5n.onnx --fp16
"""

import os
import sys
import shutil
import argparse
import subprocess
import logging

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("build_trt")


def build_with_trtexec(onnx_path: str, engine_path: str, fp16: bool = True, workspace_mb: int = 512) -> bool:
    """Use NVIDIA's trtexec CLI binary provided with JetPack."""
    trtexec_bin = shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec"
    if not os.path.exists(trtexec_bin):
        logger.warning(f"trtexec not found at standard path: {trtexec_bin}")
        return False

    cmd = [
        trtexec_bin,
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--workspace={workspace_mb}",
    ]
    if fp16:
        cmd.append("--fp16")

    logger.info(f"Executing: {' '.join(cmd)}")
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if proc.returncode == 0:
            logger.info("TensorRT engine generated successfully via trtexec!")
            return True
        else:
            logger.error(f"trtexec failed with returncode {proc.returncode}:\n{proc.stdout[-1000:]}")
            return False
    except Exception as e:
        logger.error(f"Error running trtexec: {e}")
        return False


def build_with_python_api(onnx_path: str, engine_path: str, fp16: bool = True, workspace_mb: int = 512) -> bool:
    """Use TensorRT Python Builder API."""
    try:
        import tensorrt as trt
    except ImportError:
        logger.warning("TensorRT Python module not found.")
        return False

    logger.info("Building TensorRT engine using Python API...")
    trt_logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(trt_logger)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, trt_logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for error in range(parser.num_errors):
                logger.error(f"ONNX parse error: {parser.get_error(error)}")
            return False

    config = builder.create_builder_config()
    # Workspace size for Jetson Nano 4GB
    config.max_workspace_size = workspace_mb * (1024 * 1024)

    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        logger.info("FP16 precision enabled.")

    logger.info("Serializing TensorRT engine (this may take 2-4 minutes on Jetson Nano)...")
    engine = builder.build_engine(network, config)
    if engine is None:
        logger.error("Failed to build TensorRT engine.")
        return False

    os.makedirs(os.path.dirname(os.path.abspath(engine_path)), exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(engine.serialize())

    logger.info(f"Engine saved to: {engine_path}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Build TensorRT Engine for YOLOv5n on Jetson Nano")
    parser.add_argument("--onnx", type=str, default="models/detection/yolov5n.onnx", help="Input ONNX model")
    parser.add_argument("--output", type=str, default="", help="Output .engine path")
    parser.add_argument("--fp16", action="store_true", default=True, help="Enable FP16 optimization")
    parser.add_argument("--workspace", type=int, default=512, help="Max workspace memory in MB")
    args = parser.parse_args()

    onnx_path = os.path.abspath(args.onnx)
    if not os.path.exists(onnx_path):
        logger.error(f"Input ONNX file not found: {onnx_path}")
        sys.exit(1)

    engine_path = args.output or onnx_path.replace(".onnx", "_fp16.engine")

    print("=" * 80)
    print("YOLOV5n TENSORRT ENGINE GENERATOR FOR JETSON NANO")
    print(f"  Input ONNX:   {onnx_path}")
    print(f"  Output Engine: {engine_path}")
    print(f"  Precision:     {'FP16' if args.fp16 else 'FP32'}")
    print(f"  Workspace:     {args.workspace} MB")
    print("=" * 80)

    # Try trtexec first, then Python API
    success = build_with_trtexec(onnx_path, engine_path, fp16=args.fp16, workspace_mb=args.workspace)
    if not success:
        success = build_with_python_api(onnx_path, engine_path, fp16=args.fp16, workspace_mb=args.workspace)

    if success:
        print("\nSUCCESS: TensorRT engine ready for Jetson Nano deployment!")
        sys.exit(0)
    else:
        print("\nNOTICE: TensorRT compilation requires an NVIDIA GPU with TensorRT installed.")
        print("On your Jetson Nano Developer Kit 4GB (JetPack 4.6), run:")
        print(f"    /usr/src/tensorrt/bin/trtexec --onnx={onnx_path} --saveEngine={engine_path} --fp16 --workspace=512")
        print("\nUntil then, the system will seamlessly run using ONNX Runtime (CUDA / CPU).")
        sys.exit(0)


if __name__ == "__main__":
    main()
