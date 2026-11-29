"""
ROS 2 Integration package for Rover Perception.
Provides perception node with publishers for objects, 3D distance, terrain classification, and health diagnostics.
"""

from .perception_node import RoverPerceptionNode, main as run_ros2_node

__all__ = ["RoverPerceptionNode", "run_ros2_node"]
