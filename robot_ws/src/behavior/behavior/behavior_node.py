"""Behavior node stub. Real impl: top-level orchestrator across nav, voice, perception."""
from __future__ import annotations

import rclpy
from rclpy.node import Node


class BehaviorNode(Node):
    def __init__(self) -> None:
        super().__init__("behavior_node")
        self.get_logger().info("behavior_node started")


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = BehaviorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
