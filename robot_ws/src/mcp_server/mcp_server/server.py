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
import urllib.request
from typing import Any

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from mcp.server.fastmcp import FastMCP

# Camera-feed bytes used by look_around. We subscribe to the
# /image_raw/compressed topic published by usb_cam_node — that's already
# JPEG bytes, no cv2 / cv_bridge dependency, no re-encode needed.

# Lazy: only constructed if the look_around tool is actually used.
_GEMINI_VISION_MODEL = os.environ.get("GEMINI_VISION_MODEL", "gemini-2.5-flash")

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

# Head pan/tilt soft limits. The Pico firmware also clamps these; we
# duplicate here so MCP-side errors are clear instead of silent clamps.
_HEAD_PAN_LIMIT_DEG = 90.0
_HEAD_TILT_LIMIT_DEG = 60.0

# How many turns of conversation history we keep for the chat router.
_CHAT_HISTORY_TURNS = 6  # 3 user + 3 assistant pairs

_ROUTER_SYSTEM_PROMPT = """\
You are the brain of a small personal indoor robot. You speak with a
single user.

For commands that map to one of your tools, call that tool.
For greetings, simple chitchat, basic math, or things you are confident
about, just reply with text — no tool call.
If the question needs more depth or knowledge than you have, call the
`escalate` tool; a more capable cloud model will answer.

Be concise.
"""

# Tool definitions in Ollama / OpenAI function-calling format. Qwen 2.5
# is tuned for this schema, so the model places args correctly without
# relying on JSON-schema-in-prompt instructions.
_ROUTER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "eye_state",
            "description": "Set the eye expression / mood. Use for emotional words like 'happy', 'confused', 'asleep', 'listening', 'thinking', 'speaking', 'error'. Do NOT use for direction-of-gaze — that's eye_look.",
            "parameters": {
                "type": "object",
                "properties": {
                    "state": {
                        "type": "string",
                        "enum": sorted(_VALID_EYE_STATES),
                    },
                },
                "required": ["state"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "eye_look",
            "description": "Aim the robot's eyes at a horizontal angle in degrees. -180..180; 0=forward, +right, -left.",
            "parameters": {
                "type": "object",
                "properties": {"angle_deg": {"type": "number"}},
                "required": ["angle_deg"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "eye_blink",
            "description": "Trigger one deliberate eye blink.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "eye_color",
            "description": "Set the iris color. hex_color is a string like '#3A7AFF'.",
            "parameters": {
                "type": "object",
                "properties": {"hex_color": {"type": "string"}},
                "required": ["hex_color"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "eye_tilt",
            "description": "Tilt the eyes downward for emotional expression (Wall-E style). 0=level, 25=full droop. Down only. Use for sad/curious/sleepy/disappointed feelings. Pass different left/right values for confused/asymmetric expressions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "left_deg": {"type": "number"},
                    "right_deg": {"type": "number"},
                },
                "required": ["left_deg"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "say",
            "description": "Make the robot speak text aloud via TTS.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "drive",
            "description": "Drive the robot for duration_s seconds at the given linear (m/s) and angular (rad/s) velocity. Use only for explicit movement commands.",
            "parameters": {
                "type": "object",
                "properties": {
                    "linear_x": {"type": "number"},
                    "angular_z": {"type": "number"},
                    "duration_s": {"type": "number"},
                },
                "required": ["linear_x", "angular_z", "duration_s"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "head_pan_tilt",
            "description": "Aim the robot's physical head. Use for words like 'look up/down/left/right', 'turn your head', 'face that way'. pan_deg is ±90 (positive = right), tilt_deg is ±60 (positive = up).",
            "parameters": {
                "type": "object",
                "properties": {
                    "pan_deg": {"type": "number"},
                    "tilt_deg": {"type": "number"},
                    "speed": {"type": "number", "description": "0..2400, default 1500"},
                },
                "required": ["pan_deg", "tilt_deg"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "head_center",
            "description": "Return the head to its centred (forward-facing) position.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grab",
            "description": "Set the toy-grabber servo angle (0..180 deg). Use for 'grab', 'pick up', 'release', 'open/close the gripper'.",
            "parameters": {
                "type": "object",
                "properties": {"angle_deg": {"type": "number"}},
                "required": ["angle_deg"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "look_around",
            "description": "Look at the world through the camera. Use for 'what do you see?', 'describe what's in front of you', 'is there a person/cat/etc.', 'look around'. Optional 'question' narrows the query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Optional specific question; default is a brief description.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate",
            "description": "Forward this query to a more capable cloud model. Use when you don't have a confident answer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "rephrased": {
                        "type": "string",
                        "description": "A clear, self-contained version of the user's question for the cloud model.",
                    },
                },
                "required": ["rephrased"],
            },
        },
    },
]

_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
_CHAT_MODEL = os.environ.get("HOMEBOT_CHAT_MODEL", "qwen2.5:3b")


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

        self._head_req = self.create_publisher(String, "/head/request", 10)
        self._head_lock = threading.Lock()
        self._head_event = threading.Event()
        self._head_response: dict | None = None
        self.create_subscription(String, "/head/response", self._on_head_response, 10)

        self._body_req = self.create_publisher(String, "/body/request", 10)
        self._body_lock = threading.Lock()
        self._body_event = threading.Event()
        self._body_response: dict | None = None
        # Streaming sensor state, updated on every "event"-shaped message.
        self._body_state: dict = {
            "bumpers": [False, False, False, False],
            "current_amps": None,
        }
        self.create_subscription(String, "/body/response", self._on_body_response, 10)

        # Chat router state. History is shared across all chat() callers in
        # this process; for a single-user robot that's the right default.
        self._chat_history: list[tuple[str, str]] = []
        self._chat_lock = threading.Lock()

        # Camera feed cache. /image_raw/compressed is JPEG bytes from
        # usb_cam; we keep the latest frame's bytes + format and pass
        # straight to Gemini multimodal. No cv2 / cv_bridge / numpy.
        self._latest_jpeg: bytes | None = None
        self._latest_format: str = "jpeg"
        self._frame_lock = threading.Lock()
        self._gemini_vision = None
        self.create_subscription(
            CompressedImage, "/image_raw/compressed", self._on_compressed, 1
        )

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

    def _on_head_response(self, msg: String) -> None:
        try:
            self._head_response = json.loads(msg.data)
        except json.JSONDecodeError:
            # Pico can also emit non-JSON during boot ("event: ready" etc.).
            # Treat as a benign ignore — only set the event for real replies.
            return
        self._head_event.set()

    def _on_compressed(self, msg: CompressedImage) -> None:
        # msg.format is e.g. "jpeg" or "rgb8; jpeg compressed bgr8" depending
        # on publisher; we just need the wire bytes plus a mime type.
        fmt = (msg.format or "jpeg").lower()
        if "png" in fmt:
            mime_format = "png"
        else:
            mime_format = "jpeg"
        with self._frame_lock:
            self._latest_jpeg = bytes(msg.data)
            self._latest_format = mime_format

    def _on_body_response(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        if not isinstance(payload, dict):
            return
        # Streaming sensor events update the cached state but do NOT wake a
        # waiting tool. Reply objects (have an "ok" field) set the event so
        # round-trip tools can return.
        if "event" in payload:
            ev = payload.get("event")
            if ev == "bumper":
                idx = int(payload.get("id", 0)) - 1
                if 0 <= idx < len(self._body_state["bumpers"]):
                    self._body_state["bumpers"][idx] = (
                        payload.get("state") == "pressed"
                    )
            elif ev == "current":
                self._body_state["current_amps"] = payload.get("amps")
            return
        if "ok" in payload:
            self._body_response = payload
            self._body_event.set()

    # --- tool implementations -----------------------------------------

    def ask(
        self,
        prompt: str,
        system: str | None,
        provider: str,
        timeout_s: float,
        fmt: str | None = None,
    ) -> dict:
        with self._llm_lock:
            self._llm_event.clear()
            self._llm_response = None
            payload: dict = {"prompt": prompt, "provider": provider}
            if system:
                payload["system"] = system
            if fmt:
                payload["format"] = fmt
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

    def look_around(self, question: str | None = None) -> dict:
        with self._frame_lock:
            jpeg = self._latest_jpeg
            mime_format = self._latest_format
        if jpeg is None:
            return {
                "ok": False,
                "error": "no camera frame yet (/image_raw/compressed not publishing?)",
            }

        if self._gemini_vision is None:
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                return {"ok": False, "error": "GEMINI_API_KEY not set; vision needs cloud"}
            try:
                from google import genai

                self._gemini_vision = genai.Client(api_key=api_key)
            except Exception as e:
                return {"ok": False, "error": f"Gemini client init failed: {e}"}

        try:
            from google.genai import types

            prompt = (
                question
                or "Describe what you see in this camera frame. Be concise — at most two sentences."
            )
            t0 = time.monotonic()
            resp = self._gemini_vision.models.generate_content(
                model=_GEMINI_VISION_MODEL,
                contents=[
                    types.Part.from_bytes(
                        data=jpeg, mime_type=f"image/{mime_format}"
                    ),
                    prompt,
                ],
            )
            wall_ms = int((time.monotonic() - t0) * 1000)
        except Exception as e:
            return {"ok": False, "error": f"Gemini vision call failed: {e}"}

        return {
            "ok": True,
            "text": (resp.text or "").strip(),
            "model": _GEMINI_VISION_MODEL,
            "image_bytes": len(jpeg),
            "image_format": mime_format,
            "wall_ms": wall_ms,
        }

    def grab(self, angle_deg: float, timeout_s: float = 3.0) -> dict:
        angle = max(0.0, min(180.0, float(angle_deg)))
        with self._body_lock:
            self._body_event.clear()
            self._body_response = None
            payload = {"cmd": "grab", "angle": angle}
            msg = String()
            msg.data = json.dumps(payload)
            self._body_req.publish(msg)
            if not self._body_event.wait(timeout=timeout_s):
                return {"ok": False, "error": f"body bridge timed out after {timeout_s}s"}
            return self._body_response or {"ok": False, "error": "empty body response"}

    def body_state(self) -> dict:
        # Snapshot the cached sensor state. No round-trip — events stream
        # in continuously from the Pico and we always have the latest.
        return {
            "ok": True,
            "bumpers": list(self._body_state["bumpers"]),
            "current_amps": self._body_state["current_amps"],
        }

    def head_pan_tilt(
        self,
        pan_deg: float,
        tilt_deg: float,
        speed: int = 1500,
        timeout_s: float = 3.0,
    ) -> dict:
        pan = max(-_HEAD_PAN_LIMIT_DEG, min(_HEAD_PAN_LIMIT_DEG, float(pan_deg)))
        tilt = max(-_HEAD_TILT_LIMIT_DEG, min(_HEAD_TILT_LIMIT_DEG, float(tilt_deg)))
        speed = max(0, min(2400, int(speed)))
        with self._head_lock:
            self._head_event.clear()
            self._head_response = None
            payload = {"cmd": "pan_tilt", "pan": pan, "tilt": tilt, "speed": speed}
            msg = String()
            msg.data = json.dumps(payload)
            self._head_req.publish(msg)
            if not self._head_event.wait(timeout=timeout_s):
                return {"ok": False, "error": f"head bridge timed out after {timeout_s}s"}
            return self._head_response or {"ok": False, "error": "empty head response"}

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

    # --- chat router ---------------------------------------------------

    def chat(self, message: str) -> dict:
        # Stateless for now: passing the prior assistant turns back to a 3B
        # (especially synthetic "[ran tool(...)]" history strings) confuses
        # the model into echoing them as plain text instead of making fresh
        # tool calls. Reintroduce history when we encode it as proper
        # tool_calls / tool-role messages.
        messages: list[dict] = [
            {"role": "system", "content": _ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ]

        body = json.dumps(
            {
                "model": _CHAT_MODEL,
                "messages": messages,
                "tools": _ROUTER_TOOLS,
                "stream": False,
                "keep_alive": -1,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{_OLLAMA_URL}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            return {"ok": False, "error": f"local chat call failed: {e}"}

        msg = data.get("message", {}) or {}
        tool_calls = msg.get("tool_calls") or []

        if tool_calls:
            call = tool_calls[0].get("function", {}) or {}
            name = call.get("name", "")
            args = call.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if not isinstance(args, dict):
                args = {}

            if name == "escalate":
                rephrased = args.get("rephrased") or message
                cloud = self.ask(rephrased, None, "online", 60.0)
                if cloud.get("ok"):
                    text = cloud.get("text", "")
                    self._record_turn(message, text)
                    return {
                        "ok": True,
                        "action": "escalate",
                        "text": text,
                        "provider": cloud.get("provider", "gemini"),
                        "model": cloud.get("model"),
                    }
                # Cloud unreachable. Re-ask the local model without tools so
                # it has to produce a plain-text answer.
                fallback = self.ask(message, None, "local", 30.0)
                text = fallback.get("text", "")
                self._record_turn(message, text)
                return {
                    "ok": True,
                    "action": "escalate_local_fallback",
                    "text": text,
                    "provider": "local",
                    "cloud_error": cloud.get("error"),
                }

            tool_result = self._dispatch_tool(name, args)
            self._record_turn(
                message, f"[ran {name}({args}) -> ok={tool_result.get('ok')}]"
            )
            return {
                "ok": True,
                "action": "tool",
                "tool": name,
                "args": args,
                "result": tool_result,
                "provider": "local",
            }

        # No tool call -> plain answer. But if the local model's answer
        # looks like a hedge ("Escalate", "I don't know", very short for a
        # substantive question), promote it to an escalation when cloud is
        # available. The 3B sometimes writes "Escalate" as text instead of
        # actually calling the escalate tool.
        content = (msg.get("content") or "").strip()
        if self._looks_like_escalation_request(content, message):
            cloud = self.ask(message, None, "online", 60.0)
            if cloud.get("ok"):
                text = cloud.get("text", "")
                self._record_turn(message, text)
                return {
                    "ok": True,
                    "action": "escalate",
                    "text": text,
                    "provider": cloud.get("provider", "gemini"),
                    "model": cloud.get("model"),
                    "trigger": "content_cue",
                }
            # Cloud unreachable - fall through and return the local content.
        self._record_turn(message, content)
        return {"ok": True, "action": "answer", "text": content, "provider": "local"}

    @staticmethod
    def _looks_like_escalation_request(content: str, original_message: str) -> bool:
        # The 3B sometimes writes literal "Escalate" / "Pass to a smarter
        # model" instead of calling the tool. Catch those, plus very short
        # uncertain replies to substantive questions.
        c = content.lower().strip().strip(".!")
        if c in {"escalate", "pass", "forward", "i don't know", "i'm not sure"}:
            return True
        if len(content) < 4 and len(original_message) > 40:
            return True
        return False

    def _record_turn(self, user_msg: str, assistant_msg: str) -> None:
        with self._chat_lock:
            self._chat_history.append(("user", user_msg))
            self._chat_history.append(("assistant", assistant_msg))
            cap = _CHAT_HISTORY_TURNS * 2
            if len(self._chat_history) > cap:
                self._chat_history = self._chat_history[-cap:]

    def _dispatch_tool(self, tool: str, args: dict) -> dict:
        if tool == "eye_state":
            state = str(args.get("state", ""))
            if state not in _VALID_EYE_STATES:
                return {"ok": False, "error": f"invalid state {state!r}"}
            return _send_eye_command({"cmd": "state", "value": state})
        if tool == "eye_look":
            try:
                angle = float(args.get("angle_deg", 0.0))
            except (TypeError, ValueError):
                return {"ok": False, "error": "angle_deg must be a number"}
            angle = max(-180.0, min(180.0, angle))
            return _send_eye_command({"cmd": "look", "angle": angle})
        if tool == "eye_blink":
            return _send_eye_command({"cmd": "blink"})
        if tool == "eye_color":
            h = str(args.get("hex_color", "")).lstrip("#")
            if len(h) != 6 or not all(c in "0123456789abcdefABCDEF" for c in h):
                return {"ok": False, "error": f"invalid hex color {args.get('hex_color')!r}"}
            return _send_eye_command({"cmd": "color", "hex": "#" + h.upper()})
        if tool == "eye_tilt":
            try:
                left = float(args.get("left_deg", 0.0))
                right = float(args.get("right_deg", left))
            except (TypeError, ValueError):
                return {"ok": False, "error": "eye_tilt args must be numeric"}
            left = max(0.0, min(25.0, left))
            right = max(0.0, min(25.0, right))
            return _send_eye_command({"cmd": "tilt", "left": left, "right": right})
        if tool == "say":
            text = str(args.get("text", ""))
            if not text.strip():
                return {"ok": False, "error": "say(text) requires non-empty text"}
            return self.say(text, args.get("voice"), args.get("speed"), 30.0)
        if tool == "drive":
            return self.drive(
                args.get("linear_x", 0.0),
                args.get("angular_z", 0.0),
                args.get("duration_s", 1.0),
            )
        if tool == "head_pan_tilt":
            return self.head_pan_tilt(
                args.get("pan_deg", 0.0),
                args.get("tilt_deg", 0.0),
                int(args.get("speed", 1500)),
            )
        if tool == "head_center":
            return self.head_pan_tilt(0.0, 0.0)
        if tool == "grab":
            return self.grab(args.get("angle_deg", 90.0))
        if tool == "look_around":
            return self.look_around(args.get("question"))
        return {"ok": False, "error": f"unknown tool {tool!r}"}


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
def eye_tilt(left_deg: float, right_deg: float | None = None) -> dict[str, Any]:
    """Tilt each eye downward for emotional expression. Wall-E style.

    Range: 0 (level) to 25 (full droop). Down only — nothing above level.
    `right_deg` defaults to `left_deg` for symmetric droop. Use asymmetric
    values for confused / quizzical expressions.
    """
    try:
        left = float(left_deg)
    except (TypeError, ValueError):
        return {"ok": False, "error": f"left_deg must be numeric; got {left_deg!r}"}
    if right_deg is None:
        right = left
    else:
        try:
            right = float(right_deg)
        except (TypeError, ValueError):
            return {"ok": False, "error": f"right_deg must be numeric; got {right_deg!r}"}
    for label, val in (("left", left), ("right", right)):
        if not (0.0 <= val <= 25.0):
            return {
                "ok": False,
                "error": f"{label}_deg={val} out of range [0, 25]",
            }
    return _send_eye_command({"cmd": "tilt", "left": left, "right": right})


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
def look_around(question: str | None = None) -> dict[str, Any]:
    """Capture the latest camera frame and ask Gemini multimodal about it.

    Default prompt is 'describe what you see, briefly'. Pass a custom
    question string to ask something specific (e.g. 'is there a cat?').
    Requires GEMINI_API_KEY and a publishing /image_raw."""
    return _require_bridge().look_around(question)


@mcp.tool()
def grab(angle_deg: float = 90.0) -> dict[str, Any]:
    """Set the toy-grabber servo angle. 0 = fully open, 180 = fully closed
    (mechanical mapping depends on how the servo horn is mounted)."""
    return _require_bridge().grab(angle_deg)


@mcp.tool()
def body_state() -> dict[str, Any]:
    """Latest cached sensor readings from the body Pico: bumper switches and
    motor-current draw. Updated continuously from streamed events; no
    round-trip latency."""
    return _require_bridge().body_state()


@mcp.tool()
def head_pan_tilt(
    pan_deg: float = 0.0,
    tilt_deg: float = 0.0,
    speed: int = 1500,
) -> dict[str, Any]:
    """Aim the robot's physical head. pan_deg ±90 (positive = right), tilt_deg ±60 (positive = up).
    speed is 0..2400 (1500 default)."""
    return _require_bridge().head_pan_tilt(pan_deg, tilt_deg, speed)


@mcp.tool()
def head_center() -> dict[str, Any]:
    """Return the head to the centred (forward) position."""
    return _require_bridge().head_pan_tilt(0.0, 0.0)


@mcp.tool()
def chat(message: str) -> dict[str, Any]:
    """Send a natural-language message to the robot.

    Routed through a small always-loaded local model (qwen2.5:3b). The local
    model decides whether to dispatch a robot tool, answer directly, or
    escalate to Gemini for harder questions. If the cloud is unreachable
    or not configured, the local model handles the answer too.

    Returns one of:
      {"action": "tool",   "tool": "...", "args": {...}, "result": {...}}
      {"action": "answer", "text": "..."}
      {"action": "escalate", "text": "...", "provider": "gemini"|...}
      {"action": "escalate_local_fallback", "text": "...", "cloud_error": ...}
    """
    return _require_bridge().chat(message)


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
