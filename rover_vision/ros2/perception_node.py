"""
ROS 2 Perception Node for Autonomous Rover Navigation.

Publishes:
- /vision/objects         : 2D object detections [class, confidence, bbox, track_id]
- /vision/object_distance : 3D obstacle metric positions [X, Y, Z, Range, Confidence]
- /vision/terrain_class   : Heuristic terrain classification, dominant terrain, top-3 candidates
- /vision/terrain_mask    : Real-time terrain segmentation image overlay
- /vision/health          : Perception system health, FPS, latencies, RAM %, CPU %, Thermals

Compatibility:
- Seamless fallback when ROS 2 / rclpy is not installed (e.g. Windows PC or barebones JetPack).
- Fully compatible with ROS 2 Foxy / Galactic / Humble.
"""

import os
import sys
import time
import json
import logging
from typing import Dict, Any, Optional

# Ensure project root in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from rover_vision.pipeline.perception_pipeline import PerceptionPipeline, PerceptionOutput

logger = logging.getLogger("rover_vision.ros2")

# Check ROS 2 rclpy availability
ROS2_AVAILABLE = False
try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String, Header
    from sensor_msgs.msg import Image
    from cv_bridge import CvBridge
    ROS2_AVAILABLE = True
except ImportError:
    Node = object
    ROS2_AVAILABLE = False


class RoverPerceptionNode(Node if ROS2_AVAILABLE else object):
    """
    ROS 2 perception publisher node wrapping the decoupled PerceptionPipeline.
    """

    def __init__(self, configs: Optional[Dict[str, Any]] = None):
        self.configs = configs or {}
        self.pipeline = PerceptionPipeline(self.configs)

        if not ROS2_AVAILABLE:
            logger.info("rclpy not detected. Running RoverPerceptionNode in Standalone Emulation Mode.")
            return

        super().__init__("rover_perception_node")
        logger.info("Initializing ROS 2 Rover Perception Node...")

        self.bridge = CvBridge()

        # Publishers
        self.pub_objects = self.create_publisher(String, "/vision/objects", 10)
        self.pub_distance = self.create_publisher(String, "/vision/object_distance", 10)
        self.pub_terrain = self.create_publisher(String, "/vision/terrain_class", 10)
        self.pub_mask = self.create_publisher(Image, "/vision/terrain_mask", 10)
        self.pub_health = self.create_publisher(String, "/vision/health", 10)

        # Publish timer (10 Hz)
        self.timer = self.create_timer(0.10, self._timer_callback)
        logger.info("ROS 2 Publishers registered: /vision/objects, /vision/object_distance, /vision/terrain_class, /vision/terrain_mask, /vision/health")

    def start(self) -> bool:
        return self.pipeline.start()

    def stop(self):
        self.pipeline.stop()

    def _timer_callback(self):
        """Periodic callback publishing synchronized perception telemetry."""
        output = self.pipeline.get_latest_output(timeout_sec=0.05)
        if output is None:
            return

        now_sec = time.time()

        # 1. /vision/objects
        obj_payload = {
            "timestamp": output.timestamp,
            "frame_number": output.frame_number,
            "count": len(output.detections),
            "detections": [d.to_dict() for d in output.detections],
        }
        msg_obj = String()
        msg_obj.data = json.dumps(obj_payload)
        self.pub_objects.publish(msg_obj)

        # 2. /vision/object_distance (Obstacles with valid 3D spatial points)
        valid_obstacles = [
            {
                "track_id": d.track_id,
                "class_name": d.class_name,
                "distance_m": d.distance_m,
                "euclidean_range_m": d.range_m,
                "point_3d": [float(v) for v in d.point_3d] if d.point_3d is not None else None,
                "sample_point_3d": [float(v) for v in d.sample_point_3d] if d.sample_point_3d is not None else None,
                "confidence": d.distance_confidence,
            }
            for d in output.detections if d.is_distance_valid and d.distance_m is not None
        ]
        dist_payload = {
            "timestamp": output.timestamp,
            "obstacle_count": len(valid_obstacles),
            "obstacles": valid_obstacles,
        }
        msg_dist = String()
        msg_dist.data = json.dumps(dist_payload)
        self.pub_distance.publish(msg_dist)

        # 3. /vision/terrain_class
        if output.terrain is not None:
            ter_payload = output.terrain.to_dict()
            msg_ter = String()
            msg_ter.data = json.dumps(ter_payload)
            self.pub_terrain.publish(msg_ter)

            # 4. /vision/terrain_mask
            overlay = self.pipeline.segmenter.create_overlay(output.color_image, output.terrain)
            img_msg = self.bridge.cv2_to_imgmsg(overlay, encoding="bgr8")
            img_msg.header.stamp = self.get_clock().now().to_msg()
            img_msg.header.frame_id = "camera_color_optical_frame"
            self.pub_mask.publish(img_msg)

        # 5. /vision/health
        health_payload = {
            "timestamp": now_sec,
            "camera": output.camera_health.to_dict(),
            "telemetry": output.telemetry.to_dict(),
        }
        msg_health = String()
        msg_health.data = json.dumps(health_payload)
        self.pub_health.publish(msg_health)

    def run_standalone(self, duration_sec: Optional[float] = None):
        """Run standalone emulation loop when ROS 2 is not installed."""
        if not self.start():
            logger.error("Failed to start perception pipeline in standalone mode.")
            return

        logger.info("Running standalone perception loop. Press Ctrl+C to exit...")
        t0 = time.time()
        try:
            while True:
                if duration_sec and (time.time() - t0) >= duration_sec:
                    break

                output = self.pipeline.get_latest_output(timeout_sec=0.2)
                if output is not None:
                    # Log telemetry summary at 1 Hz
                    dom = output.terrain.dominant_terrain if output.terrain else "N/A"
                    logger.info(
                        f"Frame {output.frame_number}: Objects={len(output.detections)}, "
                        f"Terrain='{dom}', CamFPS={output.telemetry.camera_fps:.1f}, "
                        f"DetFPS={output.telemetry.detection_fps:.1f}, RAM={output.telemetry.ram_percent:.1f}%"
                    )
                time.sleep(0.1)
        except KeyboardInterrupt:
            logger.info("Interrupt received.")
        finally:
            self.stop()


def main():
    import yaml
    config_path = "config/jetson_nano.yaml" if os.path.exists("config/jetson_nano.yaml") else "config/camera.yaml"
    configs = {}
    if os.path.exists("config/jetson_nano.yaml"):
        with open("config/jetson_nano.yaml", "r") as f:
            configs = yaml.safe_load(f)

    if ROS2_AVAILABLE:
        rclpy.init()
        node = RoverPerceptionNode(configs)
        node.start()
        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
        finally:
            node.stop()
            node.destroy_node()
            rclpy.shutdown()
    else:
        print("[NOTICE] rclpy is not installed in the current environment.")
        print("To launch under ROS 2 on Jetson Nano, ensure you have sourced your ROS 2 environment:")
        print("    source /opt/ros/foxy/setup.bash")
        print("Starting in Standalone Telemetry Mode...\n")
        node = RoverPerceptionNode(configs)
        node.run_standalone(duration_sec=3.0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    main()
