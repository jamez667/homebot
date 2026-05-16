"""STT service node — Parakeet TDT (ONNX) on CUDA via onnx-asr.

Replaces the whisper.cpp HTTP server. Parakeet TDT 0.6B v2 is the
current #1 on the HF Open ASR English leaderboard, runs many times
faster than whisper-large on this Jetson, and emits punctuation and
capitalization natively so the LLM gets clean text without a separate
PnC pass.

Subscribes to /stt/request, publishes /stt/response. Wire format is
unchanged from the whisper.cpp-backed version so voice_node doesn't
need updating except to turn off the now-pointless speculative HTTP
path (handled there separately).

    request:  {"audio_path": "/path/to.wav", "language": "en" (optional)}
    response: {"ok": true, "text": "...", "language": "...",
               "audio_duration_ms": N, "transcribe_ms": N}
              or {"ok": false, "error": "..."}

Model is loaded once at startup. First run downloads ~600 MB of ONNX
weights into the Hugging Face cache (~/.cache/huggingface/hub); after
that it's offline.
"""

from __future__ import annotations

import json
import os
import time
import wave

import onnx_asr
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class STTServiceNode(Node):
    def __init__(self) -> None:
        super().__init__("stt_service_node")

        # nemo-parakeet-tdt-0.6b-v2 is the English model with native PnC.
        # v3 is multilingual but costs English WER; we don't need it.
        self.declare_parameter("model_name", "nemo-parakeet-tdt-0.6b-v2")
        # Provider list, in onnx-asr's preferred order. CUDA is the right
        # default on this Jetson; TensorRT would be faster but builds an
        # engine on first run (slow startup) and is harder to debug.
        self.declare_parameter(
            "providers",
            ["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        # int8 quantization shrinks the model and gives a small speedup at
        # a small accuracy cost. Off by default — float weights are already
        # fast enough and we don't need the VRAM yet.
        self.declare_parameter("quantization", "")
        self.declare_parameter("default_language", "en")

        self._model_name: str = self.get_parameter("model_name").value
        self._providers: list[str] = list(self.get_parameter("providers").value)
        quant = self.get_parameter("quantization").value
        self._quantization: str | None = quant or None
        self._default_language: str = self.get_parameter("default_language").value

        self.get_logger().info(
            f"loading {self._model_name} (providers={self._providers}, "
            f"quantization={self._quantization or 'fp32'})"
        )
        t0 = time.monotonic()
        self._model = onnx_asr.load_model(
            self._model_name,
            quantization=self._quantization,
            providers=self._providers,
        )
        load_ms = int((time.monotonic() - t0) * 1000)
        self.get_logger().info(f"model loaded in {load_ms} ms")

        self._pub = self.create_publisher(String, "/stt/response", 10)
        self._sub = self.create_subscription(
            String, "/stt/request", self._on_request, 10
        )

        # Warm up the graph so the first real turn doesn't pay the
        # CUDA-kernel JIT cost. 0.5 s of silence is enough.
        try:
            import numpy as np

            silence = np.zeros(8000, dtype=np.float32)
            self._model.recognize(silence, sample_rate=16000)
            self.get_logger().info("warmup ok")
        except Exception as e:
            self.get_logger().warn(f"warmup failed (non-fatal): {e}")

        self.get_logger().info("stt_service_node ready")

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
            text = self._model.recognize(path)
            transcribe_ms = int((time.monotonic() - t0) * 1000)
        except Exception as e:
            return self._publish_error(f"parakeet recognize failed: {e}")

        text = (text or "").strip()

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
