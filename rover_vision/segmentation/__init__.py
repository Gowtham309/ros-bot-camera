"""Terrain segmentation package."""
from .terrain_segmenter import (
    TerrainSegmenter,
    TerrainResult,
    TERRAIN_CLASSES,
    INDOOR_CLASSES,
    OUTDOOR_CLASSES,
    CLASS_DISPLAY_NAMES,
    is_indoor,
    get_display_name,
)

__all__ = [
    "TerrainSegmenter",
    "TerrainResult",
    "TERRAIN_CLASSES",
    "INDOOR_CLASSES",
    "OUTDOOR_CLASSES",
    "CLASS_DISPLAY_NAMES",
    "is_indoor",
    "get_display_name",
]

