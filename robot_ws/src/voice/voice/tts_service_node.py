"""TTS service node — wraps Kokoro via kokoro-onnx.

Subscribes to /tts/request (std_msgs/String, JSON-encoded) and publishes
metadata on /tts/response. The generated WAV is written to disk so a
downstream audio-output node (or manual `aplay`) can play it; we don't
publish the audio buffer over a ROS topic yet.

    request:  {"text": "...", "voice": "af_heart" (optional),
               "speed": 1.0 (optional)}
    response: {"ok": true, "audio_path": "/tmp/tts/<id>.wav",
               "duration_ms": N, "synth_ms": N, "voice": "...", "sr": 24000}
              or {"ok": false, "error": "..."}
"""

from __future__ import annotations

import json
import os
import time
import uuid
import wave
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from kokoro_onnx import Kokoro

_DEFAULT_MODEL = str(Path.home() / "models/kokoro/kokoro-v1.0.onnx")
_DEFAULT_VOICES = str(Path.home() / "models/kokoro/voices-v1.0.bin")


class TTSServiceNode(Node):
    def __init__(self) -> None:
        super().__init__("tts_service_node")

        self.declare_parameter("model_path", _DEFAULT_MODEL)
        self.declare_parameter("voices_path", _DEFAULT_VOICES)
        self.declare_parameter("default_voice", "af_heart")
        self.declare_parameter("default_speed", 1.0)
        self.declare_parameter("default_lang", "en-us")
        self.declare_parameter("output_dir", "/tmp/tts")

        model = self.get_parameter("model_path").value
        voices = self.get_parameter("voices_path").value
        self._default_voice: str = self.get_parameter("default_voice").value
        self._default_speed: float = float(self.get_parameter("default_speed").value)
        self._default_lang: str = self.get_parameter("default_lang").value
        self._out_dir = Path(self.get_parameter("output_dir").value)
        self._out_dir.mkdir(parents=True, exist_ok=True)

        for path, name in ((model, "model"), (voices, "voices")):
            if not os.path.exists(path):
                raise FileNotFoundError(f"Kokoro {name} file not found: {path}")

        self.get_logger().info(f"loading Kokoro from {model}")
        t0 = time.monotonic()
        self._kokoro = Kokoro(model, voices)
        self.get_logger().info(
            f"Kokoro loaded in {(time.monotonic() - t0) * 1000:.0f} ms; "
            f"{len(self._kokoro.get_voices())} voices available"
        )

        self._pub = self.create_publisher(String, "/tts/response", 10)
        self._sub = self.create_subscription(
            String, "/tts/request", self._on_request, 10
        )
        self.get_logger().info(
            f"tts_service_node ready: voice={self._default_voice}, "
            f"out={self._out_dir}"
        )

    def _on_request(self, msg: String) -> None:
        try:
            req = json.loads(msg.data)
        except json.JSONDecodeError as e:
            self._publish_error(f"invalid request JSON: {e}")
            return
        if not isinstance(req, dict) or "text" not in req:
            self._publish_error("request must be a JSON object with a 'text' field")
            return

        text = req["text"]
        if not isinstance(text, str) or not text.strip():
            self._publish_error("text must be a non-empty string")
            return

        voice = req.get("voice", self._default_voice)
        speed = float(req.get("speed", self._default_speed))
        lang = req.get("lang", self._default_lang)

        self.get_logger().info(
            f"synth: voice={voice}, speed={speed}, len={len(text)} chars"
        )
        try:
            samples, sr = self._kokoro.create(text, voice=voice, speed=speed, lang=lang)
        except Exception as e:
            self._publish_error(f"kokoro create failed: {e}")
            return

        path = self._out_dir / f"{uuid.uuid4().hex}.wav"
        try:
            self._write_wav(path, samples, sr)
        except Exception as e:
            self._publish_error(f"writing wav failed: {e}")
            return

        self._publish(
            {
                "ok": True,
                "audio_path": str(path),
                "duration_ms": int(len(samples) / sr * 1000),
                "voice": voice,
                "sr": int(sr),
            }
        )

    @staticmethod
    def _write_wav(path: Path, samples: np.ndarray, sr: int) -> None:
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(int(sr))
            w.writeframes(pcm.tobytes())

    def _publish(self, payload: dict) -> None:
        msg = String()
        msg.data = json.dumps(payload)
        self._pub.publish(msg)
        if payload.get("ok"):
            self.get_logger().info(
                f"-> {payload['audio_path']} ({payload['duration_ms']} ms audio)"
            )

    def _publish_error(self, message: str) -> None:
        self.get_logger().warn(message)
        self._publish({"ok": False, "error": message})


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = TTSServiceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
