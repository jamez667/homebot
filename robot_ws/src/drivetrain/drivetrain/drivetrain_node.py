"""Drivetrain node stub. Real impl: Hiwonder I2C driver, cmd_vel→motors, encoders→odom."""
from __future__ import annotations

import rclpy
from rclpy.node import Node


class DrivetrainNode(Node):
    def __init__(self) -> None:
        super().__init__("drivetrain_node")
        self.get_logger().info("drivetrain_node started")


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = DrivetrainNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
