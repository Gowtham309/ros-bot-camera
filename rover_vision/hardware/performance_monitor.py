"""
Jetson Nano Hardware Performance and Thermal Monitor.

Tracks:
- Camera FPS, Object Detection FPS, Terrain Recognition FPS, Pipeline End-to-End FPS.
- Detection inference latency, Terrain processing latency, Depth extraction latency (ms).
- Host CPU usage (total and per-core).
- System RAM usage (Used MB, Total MB, % Utilized).
- Swap memory usage (Used MB, Total MB).
- Hardware Thermal Sensors (CPU temp, GPU temp in Celsius) via /sys/devices/virtual/thermal.
- Jetson Nano Maxwell GPU utilization via sysfs / tegrastats parser.
- Memory and thermal warnings (OOM risk > 85% RAM, Thermal throttling risk > 75°C).
"""

import os
import sys
import time
import logging
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
import psutil

logger = logging.getLogger("rover_vision.hardware.perf")


@dataclass
class SystemTelemetry:
    """Consolidated hardware and vision pipeline performance metrics."""
    # Pipeline Rates & Latencies
    camera_fps: float = 0.0
    detection_fps: float = 0.0
    terrain_fps: float = 0.0
    pipeline_fps: float = 0.0
    
    detection_latency_ms: float = 0.0
    terrain_latency_ms: float = 0.0
    depth_latency_ms: float = 0.0
    total_latency_ms: float = 0.0

    # System Resources
    cpu_percent: float = 0.0
    cpu_cores_percent: List[float] = field(default_factory=list)
    ram_used_mb: float = 0.0
    ram_total_mb: float = 0.0
    ram_percent: float = 0.0
    swap_used_mb: float = 0.0
    swap_total_mb: float = 0.0

    # Thermals and Accelerator
    cpu_temp_c: Optional[float] = None
    gpu_temp_c: Optional[float] = None
    gpu_load_percent: Optional[float] = None

    # Alerts & Health
    memory_warning: bool = False
    thermal_warning: bool = False
    warning_message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "camera_fps": round(self.camera_fps, 1),
            "detection_fps": round(self.detection_fps, 1),
            "terrain_fps": round(self.terrain_fps, 1),
            "pipeline_fps": round(self.pipeline_fps, 1),
            "detection_latency_ms": round(self.detection_latency_ms, 1),
            "terrain_latency_ms": round(self.terrain_latency_ms, 1),
            "depth_latency_ms": round(self.depth_latency_ms, 1),
            "total_latency_ms": round(self.total_latency_ms, 1),
            "cpu_percent": round(self.cpu_percent, 1),
            "ram_used_mb": round(self.ram_used_mb, 1),
            "ram_total_mb": round(self.ram_total_mb, 1),
            "ram_percent": round(self.ram_percent, 1),
            "swap_used_mb": round(self.swap_used_mb, 1),
            "swap_total_mb": round(self.swap_total_mb, 1),
            "cpu_temp_c": round(self.cpu_temp_c, 1) if self.cpu_temp_c is not None else None,
            "gpu_temp_c": round(self.gpu_temp_c, 1) if self.gpu_temp_c is not None else None,
            "gpu_load_percent": round(self.gpu_load_percent, 1) if self.gpu_load_percent is not None else None,
            "memory_warning": self.memory_warning,
            "thermal_warning": self.thermal_warning,
            "warning_message": self.warning_message,
        }


class PerformanceMonitor:
    """
    Lightweight resource and frame-rate monitor.
    Periodically samples system resources without burdening the CPU.
    """

    def __init__(self, sample_interval_sec: float = 1.0):
        self.sample_interval = sample_interval_sec
        self._last_sample_time = 0.0
        self._cached_telemetry = SystemTelemetry()

        # Thermal zone mappings for Tegra / Jetson
        self._cpu_temp_file: Optional[str] = None
        self._gpu_temp_file: Optional[str] = None
        self._gpu_load_file: Optional[str] = None
        self._discover_jetson_sysfs()

        # Latency & FPS trackers
        self._fps_timers: Dict[str, float] = {}
        self._fps_counts: Dict[str, int] = {}
        self._rates: Dict[str, float] = {
            "camera": 0.0,
            "detection": 0.0,
            "terrain": 0.0,
            "pipeline": 0.0,
        }
        self._latencies: Dict[str, float] = {
            "detection": 0.0,
            "terrain": 0.0,
            "depth": 0.0,
        }

    def _discover_jetson_sysfs(self):
        """Locate thermal zone and GPU load sysfs entries on Jetson Linux."""
        thermal_base = "/sys/devices/virtual/thermal"
        if os.path.exists(thermal_base):
            for entry in os.listdir(thermal_base):
                if entry.startswith("thermal_zone"):
                    t_dir = os.path.join(thermal_base, entry)
                    type_file = os.path.join(t_dir, "type")
                    temp_file = os.path.join(t_dir, "temp")
                    if os.path.exists(type_file) and os.path.exists(temp_file):
                        try:
                            with open(type_file, "r") as f:
                                z_type = f.read().strip().lower()
                            if "cpu" in z_type and not self._cpu_temp_file:
                                self._cpu_temp_file = temp_file
                            elif "gpu" in z_type and not self._gpu_temp_file:
                                self._gpu_temp_file = temp_file
                        except Exception:
                            pass

        # Jetson GPU load paths
        gpu_paths = [
            "/sys/devices/platform/host1x/13e00000.host1x/nvgpu.0/load", # Jetson Nano Maxwell
            "/sys/devices/gpu.0/load",
            "/sys/class/devfreq/57000000.gpu/device/load",
        ]
        for gp in gpu_paths:
            if os.path.exists(gp):
                self._gpu_load_file = gp
                break

    def record_tick(self, name: str):
        """Record a frame event to calculate sliding FPS."""
        now = time.time()
        if name not in self._fps_timers:
            self._fps_timers[name] = now
            self._fps_counts[name] = 1
            return

        self._fps_counts[name] += 1
        dt = now - self._fps_timers[name]
        if dt >= self.sample_interval:
            self._rates[name] = self._fps_counts[name] / dt
            self._fps_counts[name] = 0
            self._fps_timers[name] = now

    def record_latency(self, name: str, latency_ms: float):
        """Record processing latency in milliseconds."""
        self._latencies[name] = float(latency_ms)

    def sample(self) -> SystemTelemetry:
        """Query and return current hardware telemetry."""
        now = time.time()
        # Return cached stats if called too rapidly
        if now - self._last_sample_time < 0.25 and self._cached_telemetry.ram_total_mb > 0:
            # Update rates and latencies dynamically
            self._cached_telemetry.camera_fps = self._rates.get("camera", 0.0)
            self._cached_telemetry.detection_fps = self._rates.get("detection", 0.0)
            self._cached_telemetry.terrain_fps = self._rates.get("terrain", 0.0)
            self._cached_telemetry.pipeline_fps = self._rates.get("pipeline", 0.0)
            self._cached_telemetry.detection_latency_ms = self._latencies.get("detection", 0.0)
            self._cached_telemetry.terrain_latency_ms = self._latencies.get("terrain", 0.0)
            self._cached_telemetry.depth_latency_ms = self._latencies.get("depth", 0.0)
            self._cached_telemetry.total_latency_ms = (
                self._cached_telemetry.detection_latency_ms +
                self._cached_telemetry.terrain_latency_ms +
                self._cached_telemetry.depth_latency_ms
            )
            return self._cached_telemetry

        self._last_sample_time = now

        # RAM & CPU
        vmem = psutil.virtual_memory()
        swap = psutil.swap_memory()
        cpu_tot = psutil.cpu_percent(interval=None)
        cpu_cores = psutil.cpu_percent(interval=None, percpu=True)

        ram_used = vmem.used / (1024 * 1024)
        ram_total = vmem.total / (1024 * 1024)
        ram_pct = vmem.percent
        swap_used = swap.used / (1024 * 1024)
        swap_total = swap.total / (1024 * 1024)

        # Thermal readings
        cpu_temp = None
        gpu_temp = None
        if self._cpu_temp_file:
            try:
                with open(self._cpu_temp_file, "r") as f:
                    cpu_temp = float(f.read().strip()) / 1000.0
            except Exception:
                pass
        if self._gpu_temp_file:
            try:
                with open(self._gpu_temp_file, "r") as f:
                    gpu_temp = float(f.read().strip()) / 1000.0
            except Exception:
                pass

        # GPU utilization on Jetson
        gpu_load = None
        if self._gpu_load_file:
            try:
                with open(self._gpu_load_file, "r") as f:
                    # Value is 0 - 1000 (permille)
                    val = float(f.read().strip())
                    gpu_load = val / 10.0
            except Exception:
                pass

        # Health warnings for 4GB Nano
        mem_warn = ram_pct > 85.0
        therm_warn = (cpu_temp is not None and cpu_temp > 75.0) or (gpu_temp is not None and gpu_temp > 75.0)

        warn_msgs = []
        if mem_warn:
            warn_msgs.append(f"High RAM usage ({ram_pct:.1f}%). Risk of OOM kill on Jetson Nano.")
        if therm_warn:
            t_max = max(t for t in [cpu_temp, gpu_temp] if t is not None)
            warn_msgs.append(f"High temperature ({t_max:.1f}°C). Hardware thermal throttling active.")

        self._cached_telemetry = SystemTelemetry(
            camera_fps=self._rates.get("camera", 0.0),
            detection_fps=self._rates.get("detection", 0.0),
            terrain_fps=self._rates.get("terrain", 0.0),
            pipeline_fps=self._rates.get("pipeline", 0.0),
            detection_latency_ms=self._latencies.get("detection", 0.0),
            terrain_latency_ms=self._latencies.get("terrain", 0.0),
            depth_latency_ms=self._latencies.get("depth", 0.0),
            total_latency_ms=(
                self._latencies.get("detection", 0.0) +
                self._latencies.get("terrain", 0.0) +
                self._latencies.get("depth", 0.0)
            ),
            cpu_percent=cpu_tot,
            cpu_cores_percent=cpu_cores,
            ram_used_mb=ram_used,
            ram_total_mb=ram_total,
            ram_percent=ram_pct,
            swap_used_mb=swap_used,
            swap_total_mb=swap_total,
            cpu_temp_c=cpu_temp,
            gpu_temp_c=gpu_temp,
            gpu_load_percent=gpu_load,
            memory_warning=mem_warn,
            thermal_warning=therm_warn,
            warning_message=" | ".join(warn_msgs),
        )

        return self._cached_telemetry

    @staticmethod
    def get_tegrastats_instruction() -> str:
        """Command line instruction for standalone Tegrastats monitoring on Jetson."""
        return (
            "To monitor real-time Jetson Nano power, RAM, and thermals in another terminal:\n"
            "    sudo tegrastats --interval 1000\n"
            "Key metrics in tegrastats output:\n"
            "  RAM: [used/total]MB\n"
            "  CPU: [%util@freq, ...]\n"
            "  GR3D_FREQ: GPU utilization %\n"
            "  thermal zones: CPU-therm, GPU-therm\n"
            "  POM_5V_IN: Total power consumption in mW (e.g. 4500mW = 4.5W)\n"
        )
