"""GUI pages package."""
from .overview_page import OverviewPage
from .camera_page import CameraPage
from .detection_page import DetectionPage
from .terrain_page import TerrainPage
from .recorder_page import RecorderPage
from .diagnostics_page import DiagnosticsPage
from .settings_page import SettingsPage

__all__ = [
    "OverviewPage",
    "CameraPage",
    "DetectionPage",
    "TerrainPage",
    "RecorderPage",
    "DiagnosticsPage",
    "SettingsPage",
]

