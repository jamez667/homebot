"""STT service node — POSTs WAVs to a local whisper.cpp HTTP server.

Subscribes to /stt/request (std_msgs/String, JSON-encoded) and publishes
the transcript on /stt/response. A `whisper-server` (whisper.cpp built
with GGML_CUDA=1) is expected to be running at `server_url`, with the
model already loaded into VRAM. This is what makes per-call latency
~200 ms instead of the ~1.5 s the CPU faster-whisper hit on this Jetson.

    request:  {"audio_path": "/path/to.wav", "language": "en" (optional)}
    response: {"ok": true, "text": "...", "language": "...",
               "audio_duration_ms": N, "transcribe_ms": N}
              or {"ok": false, "error": "..."}
"""

from __future__ import annotations

import json
import os
import time
import wave

import rclpy
import requests
from rclpy.node import Node
from std_msgs.msg import String

# Whisper's own filler when it sees silence. Treat as empty transcript.
_BLANK_MARKERS = ("[BLANK_AUDIO]", "(blank_audio)", "[BLANK]", "")


class STTServiceNode(Node):
    def __init__(self) -> None:
        super().__init__("stt_service_node")

        self.declare_parameter("server_url", "http://127.0.0.1:8786/inference")
        self.declare_parameter("default_language", "en")
        self.declare_parameter("request_timeout_s", 15.0)
        self.declare_parameter("temperature", 0.0)
        # initial_prompt biases whisper's decoder. Every captured utterance
        # in this project follows "hey jarvis", so seeding the prompt with
        # that recovers the first word that whisper would otherwise drop.
        self.declare_parameter("initial_prompt", "Hey Jarvis,")

        self._url: str = self.get_parameter("server_url").value
        self._default_language: str = self.get_parameter("default_language").value
        self._timeout: float = float(self.get_parameter("request_timeout_s").value)
        self._temperature: float = float(self.get_parameter("temperature").value)
        self._initial_prompt: str = self.get_parameter("initial_prompt").value

        self._session = requests.Session()

        self._pub = self.create_publisher(String, "/stt/response", 10)
        self._sub = self.create_subscription(
            String, "/stt/request", self._on_request, 10
        )
        self.get_logger().info(
            f"stt_service_node ready: server={self._url}, lang={self._default_language}"
        )

    def _on_request(self, msg: String) -> None:
        try:
            req = json.loads(msg.data)
        except json.JSONDecodeError as e:
            return self._publish_error(f"invalid request JSON: {e}")
        if not isinstance(req, dict) or "audio_path" not in req:
            return self._publish_error(
                "request must be a JSON object with an 'audio_path' field"
            )

        path = req["audio_path"]
        if not isinstance(path, str) or not os.path.isfile(path):
            return self._publish_error(f"audio_path not found: {path!r}")

        language = req.get("language", self._default_language)

        self.get_logger().info(f"transcribe: {path}")
        try:
            audio_ms = _wav_duration_ms(path)
        except Exception as e:
            return self._publish_error(f"bad WAV: {e}")

        try:
            t0 = time.monotonic()
            with open(path, "rb") as f:
                data = {
                    "temperature": str(self._temperature),
                    "language": language,
                    "response_format": "json",
                }
                if self._initial_prompt:
                    data["prompt"] = self._initial_prompt
                resp = self._session.post(
                    self._url,
                    files={"file": (os.path.basename(path), f, "audio/wav")},
                    data=data,
                    timeout=self._timeout,
                )
            transcribe_ms = int((time.monotonic() - t0) * 1000)
        except requests.RequestException as e:
            return self._publish_error(f"whisper-server unreachable: {e}")

        if resp.status_code != 200:
            return self._publish_error(
                f"whisper-server {resp.status_code}: {resp.text[:200]}"
            )
        try:
            text = resp.json().get("text", "").strip()
        except ValueError:
            text = resp.text.strip()

        if text in _BLANK_MARKERS:
            text = ""

        self._publish(
            {
                "ok": True,
                "text": text,
                "language": language,
                "audio_duration_ms": audio_ms,
                "transcribe_ms": transcribe_ms,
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


def _wav_duration_ms(path: str) -> int:
    with wave.open(path, "rb") as wf:
        return int(wf.getnframes() / wf.getframerate() * 1000)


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
