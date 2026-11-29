"""
Hardware abstraction and diagnostics package for Rover Vision.
Provides hardware environment detection, Jetson Nano system monitoring, and tegrastats telemetry.
"""

from .jetson_env import JetsonEnvironment, EnvironmentReport
from .performance_monitor import PerformanceMonitor, SystemTelemetry

__all__ = [
    "JetsonEnvironment",
    "EnvironmentReport",
    "PerformanceMonitor",
    "SystemTelemetry",
]
