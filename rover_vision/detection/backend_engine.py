"""
Inference Backend Execution Engines for YOLOv5n.

Supports 3-tier prioritized execution:
1. TensorRT Engine (.engine / FP16) for maximum throughput on NVIDIA Jetson GPU.
2. ONNX Runtime with CUDA Execution Provider (CUDAExecutionProvider).
3. ONNX Runtime with CPU Execution Provider (CPUExecutionProvider) fallback.

Zero memory leakage, pinned buffer reuse, and graceful fallback.
"""

import os
import sys
import logging
from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import onnxruntime as ort

logger = logging.getLogger("rover_vision.detection.backend")


class InferenceBackend(ABC):
    """Abstract interface for detection inference engines."""

    @abstractmethod
    def infer(self, input_tensor: np.ndarray) -> np.ndarray:
        """Run model forward pass on preprocessed float32/float16 input tensor (1, 3, H, W)."""
        pass

    @abstractmethod
    def get_input_shape(self) -> Tuple[int, ...]:
        """Return expected input tensor shape."""
        pass

    @abstractmethod
    def get_backend_name(self) -> str:
        """Return human-readable backend identifier."""
        pass


class OnnxRuntimeBackend(InferenceBackend):
    """ONNX Runtime execution backend supporting CUDA, TensorRT, and CPU providers."""

    def __init__(self, weights_path: str, device: str = "auto"):
        self.weights_path = weights_path
        self.device = device.lower()

        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Model file not found: {weights_path}")

        # Provider prioritization
        available = ort.get_available_providers()
        providers = []

        if self.device in ["tensorrt", "auto"] and "TensorrtExecutionProvider" in available:
            # Configure TensorRT execution provider options
            trt_options = {
                "device_id": 0,
                "trt_max_workspace_size": 512 * 1024 * 1024,  # 512MB for 4GB Nano
                "trt_fp16_enable": True,
            }
            providers.append(("TensorrtExecutionProvider", trt_options))

        if self.device in ["cuda", "auto"] and "CUDAExecutionProvider" in available:
            cuda_options = {
                "device_id": 0,
                "arena_extend_strategy": "kNextPowerOfTwo",
                "gpu_mem_limit": 1024 * 1024 * 1024,  # 1GB limit for safety on 4GB Nano
                "cudnn_conv_algo_search": "DEFAULT",
            }
            providers.append(("CUDAExecutionProvider", cuda_options))

        providers.append("CPUExecutionProvider")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # On Jetson Nano's 4-core Cortex-A57, limit thread contention
        opts.intra_op_num_threads = min(4, os.cpu_count() or 4)

        logger.info(f"Initializing ONNX Runtime session with providers: {providers}")
        self.session = ort.InferenceSession(weights_path, sess_options=opts, providers=providers)
        self.active_provider = self.session.get_providers()[0]

        inputs = self.session.get_inputs()
        self.input_name = inputs[0].name
        self.input_shape = tuple(inputs[0].shape)
        self.input_type = inputs[0].type
        self.output_names = [o.name for o in self.session.get_outputs()]

        logger.info(
            f"ONNX Session Ready: Active Provider='{self.active_provider}', "
            f"Input='{self.input_name}' {self.input_shape}"
        )

    def infer(self, input_tensor: np.ndarray) -> np.ndarray:
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        return outputs[0]

    def get_input_shape(self) -> Tuple[int, ...]:
        return self.input_shape

    def get_backend_name(self) -> str:
        return f"ONNX-Runtime ({self.active_provider})"


class TensorRTNativeBackend(InferenceBackend):
    """
    Direct NVIDIA TensorRT Execution Backend using TensorRT Python runtime.
    Allocates and reuses host/device GPU buffers across frames.
    """

    def __init__(self, engine_path: str, input_shape: Tuple[int, int, int, int] = (1, 3, 640, 640)):
        self.engine_path = engine_path
        self.input_shape = input_shape

        if not os.path.exists(engine_path):
            raise FileNotFoundError(f"TensorRT engine not found: {engine_path}")

        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit
        except ImportError as e:
            raise ImportError(f"TensorRT or PyCUDA Python bindings missing: {e}")

        logger.info(f"Loading Native TensorRT Engine from: {engine_path}")
        self.trt_logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(self.trt_logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())

        if self.engine is None:
            raise RuntimeError("Failed to deserialize TensorRT engine.")

        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        # Allocate host and device buffers for inputs and outputs
        self.bindings = []
        self.host_inputs = []
        self.device_inputs = []
        self.host_outputs = []
        self.device_outputs = []

        for binding in self.engine:
            size = trt.volume(self.engine.get_binding_shape(binding)) * self.engine.max_batch_size
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))
            # Allocate page-locked host memory and device memory
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            self.bindings.append(int(device_mem))

            if self.engine.binding_is_input(binding):
                self.host_inputs.append(host_mem)
                self.device_inputs.append(device_mem)
            else:
                self.host_outputs.append(host_mem)
                self.device_outputs.append(device_mem)

        logger.info(f"Native TensorRT Engine loaded successfully: {engine_path}")

    def infer(self, input_tensor: np.ndarray) -> np.ndarray:
        import pycuda.driver as cuda
        # Copy input into page-locked host buffer
        np.copyto(self.host_inputs[0], input_tensor.ravel())
        # Transfer input data to GPU asynchronously
        cuda.memcpy_htod_async(self.device_inputs[0], self.host_inputs[0], self.stream)
        # Execute model asynchronously
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        # Transfer predictions back to host
        cuda.memcpy_dtoh_async(self.host_outputs[0], self.device_outputs[0], self.stream)
        self.stream.synchronize()

        # Reshape output to (1, 25200, 85) for YOLOv5
        out = self.host_outputs[0]
        if out.size == 25200 * 85:
            return out.reshape((1, 25200, 85))
        return out.reshape((1, -1))

    def get_input_shape(self) -> Tuple[int, ...]:
        return self.input_shape

    def get_backend_name(self) -> str:
        return "NVIDIA-TensorRT-Native (FP16 Engine)"


def create_detector_backend(
    weights_path: str,
    device: str = "auto",
    prefer_tensorrt_engine: bool = True,
    engine_path: Optional[str] = None,
) -> InferenceBackend:
    """
    Factory function for inference backend with intelligent fallback.
    
    Order of preference:
    1. Precompiled TensorRT Engine (.engine) if exists and native TensorRT is available.
    2. ONNX Runtime with TensorRT or CUDA Execution Provider.
    3. ONNX Runtime with CPU Execution Provider.
    """
    # 1. Check if user passed an .engine file directly
    if weights_path.endswith(".engine") and os.path.exists(weights_path):
        try:
            return TensorRTNativeBackend(weights_path)
        except Exception as e:
            logger.warning(f"Failed to load native TensorRT engine ({e}). Falling back to ONNX.")

    # 2. Check for companion .engine file on Jetson
    candidate_engine = engine_path or weights_path.replace(".onnx", "_fp16.engine").replace(".onnx", ".engine")
    if prefer_tensorrt_engine and os.path.exists(candidate_engine) and device.lower() in ["tensorrt", "auto"]:
        try:
            logger.info(f"Discovered optimized TensorRT engine: {candidate_engine}")
            return TensorRTNativeBackend(candidate_engine)
        except Exception as e:
            logger.warning(f"Native TensorRT loading unsuccessful ({e}). Using ONNX Runtime.")

    # 3. ONNX Runtime (TensorRT -> CUDA -> CPU)
    onnx_path = weights_path if weights_path.endswith(".onnx") else weights_path.replace(".engine", ".onnx")
    return OnnxRuntimeBackend(onnx_path, device=device)
