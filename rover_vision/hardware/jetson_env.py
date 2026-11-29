"""
Hardware Environment and Compatibility Inspection Module for NVIDIA Jetson and Host PC.

Detects:
- Host OS, Architecture, Kernel, and Platform.
- NVIDIA Jetson hardware model (Jetson Nano 4GB, Xavier, Orin, etc.).
- JetPack / L4T BSP release version.
- CUDA, cuDNN, and TensorRT runtime availability.
- OpenCV build capabilities (CUDA acceleration, GStreamer, V4L2).
- ONNX Runtime execution providers (TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider).
- Intel librealsense / pyrealsense2 device presence and USB speed descriptor.
- System RAM, Swap, and CPU topology.
- Complete dependency audit between Windows PC and Jetson Nano Developer Kit 4GB.
"""

import os
import sys
import platform
import subprocess
import logging
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
import psutil

logger = logging.getLogger("rover_vision.hardware.env")


@dataclass
class EnvironmentReport:
    """Structured diagnostics and compatibility audit report."""
    platform_system: str
    platform_machine: str
    python_version: str
    is_jetson: bool
    jetson_model: str
    l4t_version: str
    jetpack_version: str
    cuda_available: bool
    cuda_version: str
    cudnn_version: str
    tensorrt_available: bool
    tensorrt_version: str
    opencv_version: str
    opencv_cuda_enabled: bool
    onnxruntime_version: str
    onnx_providers: List[str]
    realsense_version: str
    camera_connected: bool
    camera_usb_descriptor: str
    total_ram_gb: float
    available_ram_gb: float
    total_swap_gb: float
    cpu_cores: int
    dependency_status: Dict[str, str] = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "platform_system": self.platform_system,
            "platform_machine": self.platform_machine,
            "python_version": self.python_version,
            "is_jetson": self.is_jetson,
            "jetson_model": self.jetson_model,
            "l4t_version": self.l4t_version,
            "jetpack_version": self.jetpack_version,
            "cuda_available": self.cuda_available,
            "cuda_version": self.cuda_version,
            "cudnn_version": self.cudnn_version,
            "tensorrt_available": self.tensorrt_available,
            "tensorrt_version": self.tensorrt_version,
            "opencv_version": self.opencv_version,
            "opencv_cuda_enabled": self.opencv_cuda_enabled,
            "onnxruntime_version": self.onnxruntime_version,
            "onnx_providers": self.onnx_providers,
            "realsense_version": self.realsense_version,
            "camera_connected": self.camera_connected,
            "camera_usb_descriptor": self.camera_usb_descriptor,
            "total_ram_gb": round(self.total_ram_gb, 2),
            "available_ram_gb": round(self.available_ram_gb, 2),
            "total_swap_gb": round(self.total_swap_gb, 2),
            "cpu_cores": self.cpu_cores,
            "dependency_status": self.dependency_status,
            "recommendations": self.recommendations,
        }


class JetsonEnvironment:
    """Inspector for Jetson Nano and host development environments."""

    @staticmethod
    def inspect() -> EnvironmentReport:
        """Perform a full system hardware and software inspection."""
        plat_sys = platform.system()
        plat_mach = platform.machine()
        py_ver = sys.version.split()[0]
        cpu_cores = psutil.cpu_count(logical=True) or 1

        vmem = psutil.virtual_memory()
        swap = psutil.swap_memory()
        total_ram = vmem.total / (1024 ** 3)
        avail_ram = vmem.available / (1024 ** 3)
        total_swap = swap.total / (1024 ** 3)

        # 1. Jetson Hardware & L4T Detection
        is_jetson = False
        jetson_model = "Non-Jetson (Host PC)"
        l4t_version = "N/A"
        jetpack_ver = "N/A"

        # Check /proc/device-tree/model
        dt_model_path = "/proc/device-tree/model"
        if os.path.exists(dt_model_path):
            try:
                with open(dt_model_path, "r") as f:
                    model_str = f.read().strip().replace("\x00", "")
                    if "Jetson" in model_str:
                        is_jetson = True
                        jetson_model = model_str
            except Exception:
                pass

        # Check /etc/nv_tegra_release
        tegra_release_path = "/etc/nv_tegra_release"
        if os.path.exists(tegra_release_path):
            is_jetson = True
            try:
                with open(tegra_release_path, "r") as f:
                    content = f.read().strip()
                    # Example: # R32 (release), REVISION: 7.4, GCID: 31960486, BOARD: t210ref...
                    parts = content.split(",")
                    r_part = parts[0].replace("#", "").strip() if len(parts) > 0 else ""
                    rev_part = parts[1].strip() if len(parts) > 1 else ""
                    l4t_version = f"{r_part} {rev_part}".strip()
                    if "R32" in l4t_version:
                        jetpack_ver = "JetPack 4.6.x (Ubuntu 18.04 Bionic)"
                    elif "R35" in l4t_version:
                        jetpack_ver = "JetPack 5.x (Ubuntu 20.04 Focal)"
                    elif "R36" in l4t_version:
                        jetpack_ver = "JetPack 6.x (Ubuntu 22.04 Jammy)"
            except Exception:
                l4t_version = "Unknown Tegra Release"

        # 2. CUDA Detection
        cuda_avail = False
        cuda_ver = "N/A"
        # Check nvcc
        try:
            res = subprocess.run(["nvcc", "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=2)
            if res.returncode == 0:
                cuda_avail = True
                out = res.stdout.decode()
                for line in out.splitlines():
                    if "release" in line:
                        cuda_ver = line.split("release")[-1].strip().split(",")[0]
                        break
        except Exception:
            # Fallback path check
            if os.path.exists("/usr/local/cuda-10.2"):
                cuda_avail = True
                cuda_ver = "10.2 (JetPack 4 Default)"
            elif os.path.exists("/usr/local/cuda"):
                cuda_avail = True
                cuda_ver = "Installed in /usr/local/cuda"

        # 3. cuDNN Detection
        cudnn_ver = "N/A"
        cudnn_paths = [
            "/usr/include/cudnn_version.h",
            "/usr/include/aarch64-linux-gnu/cudnn_v8.h",
            "/usr/include/cudnn.h",
        ]
        for cpath in cudnn_paths:
            if os.path.exists(cpath):
                try:
                    with open(cpath, "r") as f:
                        lines = f.readlines()
                        major, minor, patch = "", "", ""
                        for l in lines:
                            if "CUDNN_MAJOR" in l and not major:
                                major = l.strip().split()[-1]
                            elif "CUDNN_MINOR" in l and not minor:
                                minor = l.strip().split()[-1]
                            elif "CUDNN_PATCHLEVEL" in l and not patch:
                                patch = l.strip().split()[-1]
                        if major:
                            cudnn_ver = f"{major}.{minor}.{patch}"
                            break
                except Exception:
                    pass

        # 4. TensorRT Detection
        trt_avail = False
        trt_ver = "N/A"
        try:
            import tensorrt as trt
            trt_avail = True
            trt_ver = getattr(trt, "__version__", "Available")
        except ImportError:
            # Check system library existence on Jetson
            if os.path.exists("/usr/lib/aarch64-linux-gnu/libnvinfer.so"):
                trt_avail = True
                trt_ver = "System C++ library present (TensorRT 8.2 / JetPack 4)"

        # 5. OpenCV & CUDA Acceleration
        cv_ver = "N/A"
        cv_cuda = False
        try:
            import cv2
            cv_ver = cv2.__version__
            build_info = cv2.getBuildInformation()
            cv_cuda = "CUDA: YES" in build_info or "CUDA" in [cv2.cuda.getCudaEnabledDeviceCount()] if hasattr(cv2, "cuda") else False
        except Exception:
            pass

        # 6. ONNX Runtime & Providers
        ort_ver = "N/A"
        ort_providers = []
        try:
            import onnxruntime as ort
            ort_ver = ort.__version__
            ort_providers = ort.get_available_providers()
        except Exception:
            pass

        # 7. RealSense Camera & USB Speed
        rs_ver = "N/A"
        cam_conn = False
        usb_desc = "Unknown"
        try:
            import pyrealsense2 as rs
            rs_ver = rs.__version__
            ctx = rs.context()
            devices = ctx.query_devices()
            if len(devices) > 0:
                dev = devices[0]
                cam_conn = True
                if dev.supports(rs.camera_info.usb_type_descriptor):
                    usb_desc = dev.get_info(rs.camera_info.usb_type_descriptor)
        except Exception:
            pass

        # 8. Dependency Compatibility Audit for Jetson Nano
        dep_status = {}
        recommendations = []

        # pyrealsense2
        if rs_ver != "N/A":
            dep_status["pyrealsense2"] = f"Installed ({rs_ver})"
        else:
            dep_status["pyrealsense2"] = "Missing (Requires build from source with -DFORCE_RSUSB_BACKEND=true on JetPack 4)"
            recommendations.append("Build librealsense2 from source with RSUSB backend to avoid kernel patch issues on L4T 32.7.")

        # OpenCV
        if cv_ver != "N/A":
            dep_status["opencv"] = f"Installed ({cv_ver}, CUDA={cv_cuda})"
        else:
            dep_status["opencv"] = "Missing"

        # ONNX Runtime
        if "TensorrtExecutionProvider" in ort_providers:
            dep_status["onnxruntime"] = f"Installed ({ort_ver}) with TensorRT provider"
        elif "CUDAExecutionProvider" in ort_providers:
            dep_status["onnxruntime"] = f"Installed ({ort_ver}) with CUDA provider"
        else:
            dep_status["onnxruntime"] = f"Installed ({ort_ver}) [CPU only]"
            if is_jetson or plat_mach == "aarch64":
                recommendations.append("Install NVIDIA official onnxruntime-gpu wheel for JetPack 4.6 (e.g. onnxruntime_gpu-1.10.0-cp36-cp36m-linux_aarch64.whl).")

        # PySide6 check for Nano
        try:
            import PySide6
            dep_status["PySide6"] = f"Installed ({PySide6.__version__}) - Suitable for PC Workstation"
        except ImportError:
            dep_status["PySide6"] = "Not Installed (Not supported on Ubuntu 18.04 / Python 3.6)"
            recommendations.append("Use '--opencv' or '--headless' mode on Jetson Nano. PySide6 is designed for the remote desktop workstation.")

        # RAM recommendations for 4GB Nano
        if total_ram < 5.0:
            if total_swap < 3.5:
                recommendations.append("Jetson Nano has 4GB unified RAM. Enable a 4GB to 6GB swapfile (or zRAM) to prevent OOM kills during model inference.")
            recommendations.append("Set Jetson power mode to 10W MAXN: 'sudo nvpmodel -m 0' and 'sudo jetson_clocks'.")

        # USB 3.0 check
        if cam_conn and ("2." in usb_desc or "2.1" in usb_desc):
            recommendations.append("WARNING: RealSense camera negotiated USB 2.1 speed instead of USB 3.0/3.2. Check USB-C cable and use the blue USB 3.0 port on the Jetson Nano.")

        return EnvironmentReport(
            platform_system=plat_sys,
            platform_machine=plat_mach,
            python_version=py_ver,
            is_jetson=is_jetson,
            jetson_model=jetson_model,
            l4t_version=l4t_version,
            jetpack_version=jetpack_ver,
            cuda_available=cuda_avail,
            cuda_version=cuda_ver,
            cudnn_version=cudnn_ver,
            tensorrt_available=trt_avail,
            tensorrt_version=trt_ver,
            opencv_version=cv_ver,
            opencv_cuda_enabled=cv_cuda,
            onnxruntime_version=ort_ver,
            onnx_providers=ort_providers,
            realsense_version=rs_ver,
            camera_connected=cam_conn,
            camera_usb_descriptor=usb_desc,
            total_ram_gb=total_ram,
            available_ram_gb=avail_ram,
            total_swap_gb=total_swap,
            cpu_cores=cpu_cores,
            dependency_status=dep_status,
            recommendations=recommendations,
        )
