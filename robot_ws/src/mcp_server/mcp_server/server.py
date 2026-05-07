"""MCP server exposing homebot capabilities as tools.

Runs on the Jetson and serves an MCP server over HTTP (streamable transport)
on port 8765 by default. Designed to be added to a remote MCP client
(Claude Desktop / mcp-inspector / etc.) via:

    http://<jetson-host>:8765/mcp

Architecture
------------
This is also a ROS 2 node. It holds publishers/subscribers on the
existing voice topics (/llm/request, /llm/response, /tts/request,
/tts/response) and a /cmd_vel publisher for drive commands. Eye
commands go directly over UDP to the Pi at homeeyes.local:5005, which
matches how the eye renderer's protocol is defined; we don't proxy
through ROS for those.

Each tool that needs a request/response round-trip over a topic uses
a per-service Lock + Event so concurrent tool calls don't interleave.
This serializes traffic per service, which is fine for the personal
single-user case this server targets.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from typing import Any

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import String

from mcp.server.fastmcp import FastMCP

# Eye command target. The Pi listens for newline-terminated JSON over UDP.
_EYE_HOST = os.environ.get("HOMEEYES_HOST", "homeeyes.local")
_EYE_PORT = int(os.environ.get("HOMEEYES_PORT", "5005"))

_VALID_EYE_STATES = {
    "idle", "listening", "thinking", "speaking",
    "happy", "confused", "asleep", "error",
}

# Drive safety caps. Tracked indoor robot: linear < 0.5 m/s, angular < 1.5 rad/s.
_MAX_LINEAR = 0.5
_MAX_ANGULAR = 1.5
_MAX_DURATION = 5.0


class HomebotBridge(Node):
    """rclpy bridge: publishers/subscribers backing the MCP tools."""

    def __init__(self) -> None:
        super().__init__("mcp_homebot_bridge")

        self._cmd_vel = self.create_publisher(Twist, "/cmd_vel", 10)

        self._llm_req = self.create_publisher(String, "/llm/request", 10)
        self._llm_lock = threading.Lock()
        self._llm_event = threading.Event()
        self._llm_response: dict | None = None
        self.create_subscription(String, "/llm/response", self._on_llm_response, 10)

        self._tts_req = self.create_publisher(String, "/tts/request", 10)
        self._tts_lock = threading.Lock()
        self._tts_event = threading.Event()
        self._tts_response: dict | None = None
        self.create_subscription(String, "/tts/response", self._on_tts_response, 10)

        self.get_logger().info(
            f"mcp_homebot_bridge ready (eyes -> {_EYE_HOST}:{_EYE_PORT})"
        )

    # --- response handlers (run in rclpy spin thread) -------------------

    def _on_llm_response(self, msg: String) -> None:
        try:
            self._llm_response = json.loads(msg.data)
        except json.JSONDecodeError:
            self._llm_response = {"ok": False, "error": "non-JSON LLM response"}
        self._llm_event.set()

    def _on_tts_response(self, msg: String) -> None:
        try:
            self._tts_response = json.loads(msg.data)
        except json.JSONDecodeError:
            self._tts_response = {"ok": False, "error": "non-JSON TTS response"}
        self._tts_event.set()

    # --- tool implementations -----------------------------------------

    def ask(self, prompt: str, system: str | None, provider: str, timeout_s: float) -> dict:
        with self._llm_lock:
            self._llm_event.clear()
            self._llm_response = None
            payload: dict = {"prompt": prompt, "provider": provider}
            if system:
                payload["system"] = system
            msg = String()
            msg.data = json.dumps(payload)
            self._llm_req.publish(msg)
            if not self._llm_event.wait(timeout=timeout_s):
                return {"ok": False, "error": f"LLM timed out after {timeout_s}s"}
            return self._llm_response or {"ok": False, "error": "empty LLM response"}

    def say(self, text: str, voice: str | None, speed: float | None, timeout_s: float) -> dict:
        with self._tts_lock:
            self._tts_event.clear()
            self._tts_response = None
            payload: dict = {"text": text}
            if voice:
                payload["voice"] = voice
            if speed is not None:
                payload["speed"] = speed
            msg = String()
            msg.data = json.dumps(payload)
            self._tts_req.publish(msg)
            if not self._tts_event.wait(timeout=timeout_s):
                return {"ok": False, "error": f"TTS timed out after {timeout_s}s"}
            return self._tts_response or {"ok": False, "error": "empty TTS response"}

    def drive(self, linear_x: float, angular_z: float, duration_s: float) -> dict:
        linear_x = max(-_MAX_LINEAR, min(_MAX_LINEAR, float(linear_x)))
        angular_z = max(-_MAX_ANGULAR, min(_MAX_ANGULAR, float(angular_z)))
        duration_s = max(0.0, min(_MAX_DURATION, float(duration_s)))

        twist = Twist()
        twist.linear.x = linear_x
        twist.angular.z = angular_z
        self._cmd_vel.publish(twist)
        time.sleep(duration_s)
        # Stop
        stop = Twist()
        self._cmd_vel.publish(stop)
        return {
            "ok": True,
            "linear_x": linear_x,
            "angular_z": angular_z,
            "duration_s": duration_s,
            "clamped_to": {
                "linear_max": _MAX_LINEAR,
                "angular_max": _MAX_ANGULAR,
                "duration_max": _MAX_DURATION,
            },
        }


def _send_eye_command(cmd: dict) -> dict:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(2.0)
        sock.sendto((json.dumps(cmd) + "\n").encode("utf-8"), (_EYE_HOST, _EYE_PORT))
        sock.close()
        return {"ok": True, "sent": cmd}
    except OSError as e:
        return {"ok": False, "error": f"UDP send failed: {e}", "sent": cmd}


# Module-level FastMCP server. Tools registered below; see main() for run.
mcp = FastMCP("homebot", host="0.0.0.0", port=8765)
_bridge: HomebotBridge | None = None


def _require_bridge() -> HomebotBridge:
    if _bridge is None:
        raise RuntimeError("ROS bridge not initialized")
    return _bridge


# --- tools ----------------------------------------------------------------


@mcp.tool()
def eye_state(state: str) -> dict[str, Any]:
    """Set the robot's eye animation state.

    Valid states: idle, listening, thinking, speaking, happy, confused, asleep, error.
    """
    if state not in _VALID_EYE_STATES:
        return {
            "ok": False,
            "error": f"invalid state {state!r}",
            "valid": sorted(_VALID_EYE_STATES),
        }
    return _send_eye_command({"cmd": "state", "value": state})


@mcp.tool()
def eye_look(angle_deg: float) -> dict[str, Any]:
    """Aim the eyes at a horizontal angle in degrees (-180 to 180; 0 = forward)."""
    angle = float(angle_deg)
    if not -180.0 <= angle <= 180.0:
        return {"ok": False, "error": f"angle {angle} out of range [-180, 180]"}
    return _send_eye_command({"cmd": "look", "angle": angle})


@mcp.tool()
def eye_blink() -> dict[str, Any]:
    """Trigger a single deliberate eye blink."""
    return _send_eye_command({"cmd": "blink"})


@mcp.tool()
def eye_color(hex_color: str) -> dict[str, Any]:
    """Set the iris color (hex string like #3A7AFF). Ignored by the 'error' state."""
    s = hex_color.lstrip("#")
    if len(s) != 6 or not all(c in "0123456789abcdefABCDEF" for c in s):
        return {"ok": False, "error": f"invalid hex color {hex_color!r}"}
    return _send_eye_command({"cmd": "color", "hex": "#" + s.upper()})


@mcp.tool()
def ask(
    prompt: str,
    system: str | None = None,
    provider: str = "auto",
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Ask the local LLM service. Auto-routes to Gemini when online, Ollama (local) otherwise.

    provider: 'auto' | 'online' | 'local'.
    """
    return _require_bridge().ask(prompt, system, provider, timeout_s)


@mcp.tool()
def say(
    text: str,
    voice: str | None = None,
    speed: float | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Synthesize speech via Kokoro TTS. Returns the WAV path for downstream playback.

    voice: e.g. 'af_heart' (default), 'af_sarah'. speed: 0.5-2.0.
    """
    return _require_bridge().say(text, voice, speed, timeout_s)


@mcp.tool()
def drive(
    linear_x: float = 0.0,
    angular_z: float = 0.0,
    duration_s: float = 1.0,
) -> dict[str, Any]:
    """Drive the robot at a velocity for a duration, then stop.

    Velocities are clamped to safe indoor limits (±0.5 m/s linear, ±1.5 rad/s angular,
    ≤5 s duration). Publishes a stop twist when the duration elapses.
    """
    return _require_bridge().drive(linear_x, angular_z, duration_s)


@mcp.tool()
def health() -> dict[str, Any]:
    """Quick status snapshot: which subsystems look reachable from this server."""
    out: dict[str, Any] = {}

    # Ollama
    try:
        import urllib.request
        with urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=2.0) as r:
            out["ollama"] = {"ok": True, "version": json.loads(r.read())["version"]}
    except Exception as e:
        out["ollama"] = {"ok": False, "error": str(e)}

    # Gemini key (don't probe the API; just whether configured)
    out["gemini_configured"] = bool(os.environ.get("GEMINI_API_KEY"))

    # Pi reachability via DNS + a 1-byte UDP probe (no echo expected, but
    # any send error tells us routing is broken).
    try:
        ip = socket.gethostbyname(_EYE_HOST)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(1.0)
        sock.sendto(b"", (ip, _EYE_PORT))
        sock.close()
        out["pi_eyes"] = {"ok": True, "host": _EYE_HOST, "ip": ip, "port": _EYE_PORT}
    except Exception as e:
        out["pi_eyes"] = {"ok": False, "error": str(e), "host": _EYE_HOST}

    return out


# --- entry point --------------------------------------------------------


def main(args: list[str] | None = None) -> None:
    global _bridge

    rclpy.init(args=args)
    _bridge = HomebotBridge()

    # Spin rclpy in a daemon thread so MCP's HTTP server can own the main thread.
    spin_thread = threading.Thread(
        target=rclpy.spin, args=(_bridge,), name="rclpy-spin", daemon=True
    )
    spin_thread.start()

    # Brief wait for DDS discovery so the first tool call doesn't lose its publish.
    time.sleep(1.0)

    try:
        mcp.run(transport="streamable-http")
    finally:
        _bridge.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
