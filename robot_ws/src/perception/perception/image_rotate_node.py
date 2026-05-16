"""Rotate /image_raw/compressed and republish on /image_rotated/compressed.

The InnoMaker UVC webcam is mounted upside-down on the head; rather than
rotating it in hardware (and risking the cable strain that comes with
that), we re-encode each JPEG at 180° here so every downstream consumer
sees a right-side-up world.

Param `rotation_deg` accepts 0/90/180/270. JPEG-in → JPEG-out so we keep
the existing image_transport plumbing intact.
"""

from __future__ import annotations

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

_ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


class ImageRotateNode(Node):
    def __init__(self) -> None:
        super().__init__("image_rotate_node")
        self.declare_parameter("rotation_deg", 180)
        self.declare_parameter("input_topic", "/image_raw/compressed")
        self.declare_parameter("output_topic", "/image_rotated/compressed")
        self.declare_parameter("jpeg_quality", 85)

        rot = int(self.get_parameter("rotation_deg").value)
        in_topic = self.get_parameter("input_topic").value
        out_topic = self.get_parameter("output_topic").value
        self._jpeg_quality = int(self.get_parameter("jpeg_quality").value)

        if rot not in (0, *_ROTATIONS):
            raise ValueError(
                f"rotation_deg must be 0, 90, 180, or 270; got {rot}"
            )
        self._rot_code = _ROTATIONS.get(rot)  # None for 0 = passthrough
        self._encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality]

        self._pub = self.create_publisher(CompressedImage, out_topic, 10)
        self.create_subscription(CompressedImage, in_topic, self._on_image, 10)

        self.get_logger().info(
            f"image_rotate_node ready: {in_topic} -> {out_topic} "
            f"({rot}° rotation, JPEG q={self._jpeg_quality})"
        )

    def _on_image(self, msg: CompressedImage) -> None:
        if self._rot_code is None:
            # Passthrough still re-publishes so consumers can pick one topic.
            self._pub.publish(msg)
            return
        try:
            buf = np.frombuffer(msg.data, dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None:
                return
            rotated = cv2.rotate(img, self._rot_code)
            ok, encoded = cv2.imencode(".jpg", rotated, self._encode_params)
            if not ok:
                return
        except Exception as e:
            self.get_logger().warn(f"rotate failed: {e}")
            return

        out = CompressedImage()
        out.header = msg.header
        out.format = "jpeg"
        out.data = encoded.tobytes()
        self._pub.publish(out)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = ImageRotateNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
