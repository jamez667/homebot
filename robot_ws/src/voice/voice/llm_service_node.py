"""LLM service node — Gemini (online) with local Ollama (offline) fallback.

Subscribes to /llm/request (std_msgs/String, JSON) and publishes the
response on /llm/response. Routes between two backends:

  - online (preferred): Google Gemini via google-genai SDK
  - local (fallback):   local Ollama HTTP at 127.0.0.1:11434

Selection logic:
  - per-request "provider": "online" | "local" | "auto" (default "auto")
  - "auto" tries online first if GEMINI_API_KEY is set; on any error
    (timeout, connection, API rejection) falls back to local
  - explicit "online" with no key, or with a network failure, errors out

Wire format:
  request:  {"prompt": "...",
             "system":   "..." (optional),
             "provider": "auto" | "online" | "local" (optional)}
  response: {"ok": true, "text": "...",
             "provider": "gemini" | "ollama",
             "model": "...",
             "prompt_tokens": N, "response_tokens": N,
             "wall_ms": N}
            or {"ok": false, "error": "..."}
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class LLMServiceNode(Node):
    def __init__(self) -> None:
        super().__init__("llm_service_node")

        self.declare_parameter("local_model", "qwen2.5:3b")
        self.declare_parameter("ollama_url", "http://127.0.0.1:11434")
        self.declare_parameter("ollama_timeout_s", 120.0)
        # -1 = keep loaded forever; "5m" / "1h" also accepted by Ollama.
        # We default to forever for the local model so the chat router has
        # zero cold-start latency.
        self.declare_parameter("local_keep_alive", -1)
        self.declare_parameter("cloud_model", "gemini-2.5-flash")
        self.declare_parameter("cloud_timeout_s", 30.0)

        self._local_model: str = self.get_parameter("local_model").value
        self._ollama_url: str = self.get_parameter("ollama_url").value
        self._ollama_timeout: float = self.get_parameter("ollama_timeout_s").value
        self._local_keep_alive = self.get_parameter("local_keep_alive").value
        self._cloud_model: str = self.get_parameter("cloud_model").value
        self._cloud_timeout: float = self.get_parameter("cloud_timeout_s").value

        self._gemini_client = None
        api_key = os.environ.get("GEMINI_API_KEY")
        if api_key:
            try:
                from google import genai

                self._gemini_client = genai.Client(api_key=api_key)
                self.get_logger().info(
                    f"Gemini client ready: model={self._cloud_model}"
                )
            except Exception as e:
                self.get_logger().warn(f"Gemini client init failed: {e}")
        else:
            self.get_logger().info(
                "GEMINI_API_KEY not set; only local path available"
            )

        self._pub = self.create_publisher(String, "/llm/response", 10)
        self._sub = self.create_subscription(
            String, "/llm/request", self._on_request, 10
        )

        self.get_logger().info(
            f"llm_service_node ready: local={self._local_model}, "
            f"cloud={self._cloud_model}, "
            f"online={'available' if self._gemini_client else 'disabled'}"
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
        if not isinstance(prompt, str) or not prompt.strip():
            self._publish_error("prompt must be a non-empty string")
            return
        system = req.get("system")
        provider = req.get("provider", "auto")
        if provider not in {"auto", "online", "local"}:
            self._publish_error(
                f"provider must be one of 'auto', 'online', 'local'; got {provider!r}"
            )
            return
        # Optional structured-output hint: "json" forces JSON-only response.
        # Both Gemini (response_mime_type) and Ollama (format=json) honor this.
        fmt = req.get("format")
        if fmt is not None and fmt != "json":
            self._publish_error(f"format must be 'json' or omitted; got {fmt!r}")
            return

        self.get_logger().info(f"generate ({provider}, fmt={fmt}): {prompt!r}")

        order = self._provider_order(provider)
        last_error: str | None = None
        for backend in order:
            try:
                if backend == "online":
                    if not self._gemini_client:
                        raise RuntimeError("Gemini not configured (GEMINI_API_KEY unset)")
                    result = self._gemini(prompt, system, fmt)
                else:
                    result = self._ollama(prompt, system, fmt)
                self._publish(result)
                return
            except Exception as e:
                msg_text = f"{backend} failed: {e}"
                self.get_logger().warn(msg_text)
                last_error = msg_text
                # only fall through if more backends remain
                continue
        self._publish_error(f"all backends failed; last: {last_error}")

    def _provider_order(self, provider: str) -> list[str]:
        if provider == "online":
            return ["online"]
        if provider == "local":
            return ["local"]
        # auto: prefer online when configured, else go straight to local
        return ["online", "local"] if self._gemini_client else ["local"]

    def _gemini(self, prompt: str, system: str | None, fmt: str | None = None) -> dict:
        from google.genai import types  # local import keeps non-online path light

        config_kwargs: dict = {}
        if system:
            config_kwargs["system_instruction"] = system
        if fmt == "json":
            config_kwargs["response_mime_type"] = "application/json"
        config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None

        t0 = time.monotonic()
        resp = self._gemini_client.models.generate_content(
            model=self._cloud_model,
            contents=prompt,
            config=config,
        )
        wall_ms = (time.monotonic() - t0) * 1000.0

        usage = getattr(resp, "usage_metadata", None)
        prompt_tokens = getattr(usage, "prompt_token_count", 0) if usage else 0
        response_tokens = getattr(usage, "candidates_token_count", 0) if usage else 0

        return {
            "ok": True,
            "text": (resp.text or "").strip(),
            "provider": "gemini",
            "model": self._cloud_model,
            "prompt_tokens": int(prompt_tokens or 0),
            "response_tokens": int(response_tokens or 0),
            "wall_ms": int(wall_ms),
        }

    def _ollama(self, prompt: str, system: str | None, fmt: str | None = None) -> dict:
        payload: dict = {
            "model": self._local_model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": self._local_keep_alive,
        }
        if system:
            payload["system"] = system
        if fmt == "json":
            payload["format"] = "json"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self._ollama_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=self._ollama_timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        wall_ms = (time.monotonic() - t0) * 1000.0
        return {
            "ok": True,
            "text": (data.get("response") or "").strip(),
            "provider": "ollama",
            "model": self._local_model,
            "prompt_tokens": int(data.get("prompt_eval_count", 0)),
            "response_tokens": int(data.get("eval_count", 0)),
            "wall_ms": int(wall_ms),
        }

    def _publish(self, payload: dict) -> None:
        msg = String()
        msg.data = json.dumps(payload)
        self._pub.publish(msg)
        if payload.get("ok"):
            self.get_logger().info(
                f"-> [{payload['provider']}] {payload['response_tokens']} tok "
                f"in {payload['wall_ms']} ms"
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
