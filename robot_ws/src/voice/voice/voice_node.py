"""Voice node stub. Real impl: wake-word → STT → LLM → TTS pipeline."""
from __future__ import annotations

import rclpy
from rclpy.node import Node


class VoiceNode(Node):
    def __init__(self) -> None:
        super().__init__("voice_node")
        self.get_logger().info("voice_node started")


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = VoiceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
