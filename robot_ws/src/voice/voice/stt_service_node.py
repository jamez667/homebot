"""STT service node — wraps faster-whisper.

Subscribes to /stt/request (std_msgs/String, JSON-encoded) and publishes
the transcript on /stt/response. The audio source is a path to a WAV
file on disk; a future mic-capture node will write captured utterances
to /tmp/stt-input/ and post their paths here.

    request:  {"audio_path": "/path/to.wav", "language": "en" (optional)}
    response: {"ok": true, "text": "...", "language": "...",
               "audio_duration_ms": N, "transcribe_ms": N}
              or {"ok": false, "error": "..."}
"""

from __future__ import annotations

import json
import os
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from faster_whisper import WhisperModel


class STTServiceNode(Node):
    def __init__(self) -> None:
        super().__init__("stt_service_node")

        self.declare_parameter("model_size", "base.en")
        self.declare_parameter("device", "cpu")
        self.declare_parameter("compute_type", "int8")
        self.declare_parameter("default_language", "en")
        self.declare_parameter("beam_size", 5)

        size: str = self.get_parameter("model_size").value
        device: str = self.get_parameter("device").value
        compute_type: str = self.get_parameter("compute_type").value
        self._default_language: str = self.get_parameter("default_language").value
        self._beam_size: int = int(self.get_parameter("beam_size").value)

        self.get_logger().info(
            f"loading whisper: {size} on {device} ({compute_type})"
        )
        t0 = time.monotonic()
        self._model = WhisperModel(size, device=device, compute_type=compute_type)
        self.get_logger().info(
            f"whisper loaded in {(time.monotonic() - t0) * 1000:.0f} ms"
        )

        self._pub = self.create_publisher(String, "/stt/response", 10)
        self._sub = self.create_subscription(
            String, "/stt/request", self._on_request, 10
        )
        self.get_logger().info("stt_service_node ready")

    def _on_request(self, msg: String) -> None:
        try:
            req = json.loads(msg.data)
        except json.JSONDecodeError as e:
            self._publish_error(f"invalid request JSON: {e}")
            return
        if not isinstance(req, dict) or "audio_path" not in req:
            self._publish_error(
                "request must be a JSON object with an 'audio_path' field"
            )
            return

        path = req["audio_path"]
        if not isinstance(path, str) or not os.path.isfile(path):
            self._publish_error(f"audio_path not found: {path!r}")
            return

        language = req.get("language", self._default_language)

        self.get_logger().info(f"transcribe: {path}")
        try:
            t0 = time.monotonic()
            segments, info = self._model.transcribe(
                path, language=language, beam_size=self._beam_size
            )
            text = "".join(s.text for s in segments).strip()
            transcribe_ms = (time.monotonic() - t0) * 1000.0
        except Exception as e:
            self._publish_error(f"transcribe failed: {e}")
            return

        self._publish(
            {
                "ok": True,
                "text": text,
                "language": info.language,
                "audio_duration_ms": int(info.duration * 1000),
                "transcribe_ms": int(transcribe_ms),
            }
        )

    def _publish(self, payload: dict) -> None:
        msg = String()
        msg.data = json.dumps(payload)
        self._pub.publish(msg)
        if payload.get("ok"):
            self.get_logger().info(
                f"-> {payload['text']!r} ({payload['transcribe_ms']} ms for "
                f"{payload['audio_duration_ms']} ms audio)"
            )

    def _publish_error(self, message: str) -> None:
        self.get_logger().warn(message)
        self._publish({"ok": False, "error": message})


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = STTServiceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
