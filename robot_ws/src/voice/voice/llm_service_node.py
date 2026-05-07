"""LLM service node — wraps a local Ollama server.

Subscribes to /llm/request (std_msgs/String, JSON-encoded payload) and
publishes a response on /llm/response. The JSON payload format is:

    request:  {"prompt": "...", "system": "..." (optional)}
    response: {"text": "...", "prompt_tokens": N, "response_tokens": N,
               "gen_ms": N, "ok": true} or {"ok": false, "error": "..."}

Topic-based for v0; will likely promote to a proper srv (Generate.srv in
homebot_msgs) once multiple voice services are wired together.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class LLMServiceNode(Node):
    def __init__(self) -> None:
        super().__init__("llm_service_node")

        self.declare_parameter("model", "qwen2.5:3b")
        self.declare_parameter("ollama_url", "http://127.0.0.1:11434")
        self.declare_parameter("timeout_s", 120.0)

        self._model: str = self.get_parameter("model").value
        self._url: str = self.get_parameter("ollama_url").value
        self._timeout: float = self.get_parameter("timeout_s").value

        self._pub = self.create_publisher(String, "/llm/response", 10)
        self._sub = self.create_subscription(
            String, "/llm/request", self._on_request, 10
        )

        self.get_logger().info(
            f"llm_service_node ready: model={self._model}, ollama={self._url}"
        )

    def _on_request(self, msg: String) -> None:
        try:
            req = json.loads(msg.data)
        except json.JSONDecodeError as e:
            self._publish_error(f"invalid request JSON: {e}")
            return
        if not isinstance(req, dict) or "prompt" not in req:
            self._publish_error("request must be a JSON object with a 'prompt' field")
            return

        prompt = req["prompt"]
        system = req.get("system")
        if not isinstance(prompt, str) or not prompt.strip():
            self._publish_error("prompt must be a non-empty string")
            return

        self.get_logger().info(f"generate: {prompt!r}")
        try:
            result = self._generate(prompt, system)
        except Exception as e:
            self._publish_error(f"ollama call failed: {e}")
            return

        self._publish(result)

    def _generate(self, prompt: str, system: str | None) -> dict:
        payload: dict = {"model": self._model, "prompt": prompt, "stream": False}
        if system:
            payload["system"] = system
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self._url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        wall_ms = (time.monotonic() - t0) * 1000.0
        return {
            "ok": True,
            "text": data.get("response", ""),
            "prompt_tokens": int(data.get("prompt_eval_count", 0)),
            "response_tokens": int(data.get("eval_count", 0)),
            "gen_ms": int(data.get("eval_duration", 0) / 1e6),
            "wall_ms": int(wall_ms),
        }

    def _publish(self, payload: dict) -> None:
        msg = String()
        msg.data = json.dumps(payload)
        self._pub.publish(msg)
        if payload.get("ok"):
            self.get_logger().info(
                f"-> {payload['response_tokens']} tok in "
                f"{payload['gen_ms']} ms ({payload['wall_ms']} ms wall)"
            )

    def _publish_error(self, message: str) -> None:
        self.get_logger().warn(message)
        self._publish({"ok": False, "error": message})


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = LLMServiceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
