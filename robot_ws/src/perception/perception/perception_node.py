"""Perception node stub. Real impl: aggregate sensor streams, VLM scene queries."""
from __future__ import annotations

import rclpy
from rclpy.node import Node


class PerceptionNode(Node):
    def __init__(self) -> None:
        super().__init__("perception_node")
        self.get_logger().info("perception_node started")


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
