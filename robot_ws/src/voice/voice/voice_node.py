"""Wake-word → STT → LLM → TTS voice loop.

Owns the ReSpeaker mic stream and runs a small state machine:

  IDLE     openWakeWord scans 80 ms frames for "hey jarvis"
  CAPTURE  webrtcvad gates a fresh recording until trailing silence
  THINK    publishes the WAV to /stt/request, then the transcript to
           /llm/request, waits for replies on /stt/response and
           /llm/response
  SPEAK    publishes the LLM reply to /tts/request, then sleeps for the
           reported audio_duration_ms so we don't wake on our own voice

Models load once at startup (per CLAUDE.md). Single-turn — no history
is fed back into the LLM. The existing STT/LLM/TTS service nodes do
the heavy lifting; this node is just the orchestrator + mic owner.
"""

from __future__ import annotations

import base64
import datetime
import io
import json
import os
import queue
import random
import threading
import time
import uuid
import wave
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import rclpy
import requests
import serial
import sounddevice as sd
import webrtcvad
from openwakeword.model import Model as WakeModel
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

# Substrings (case-insensitive) that route the turn through Gemini Vision
# on the latest camera frame instead of the text LLM. Keep tight — a stray
# "look" in a non-vision question shouldn't trigger a 6 s Gemini call.
_VISION_TRIGGERS = (
    "what do you see",
    "what can you see",
    "can you see",
    "look around",
    "look at this",
    "look at that",
    "look at the",
    "describe what",
    "describe this",
    "describe that",
    "describe the",
    "what's that",
    "what's this",
    "what is that",
    "what is this",
    "what color",
    "what's in front",
    "what is in front",
)

SR = 16000
WW_CHUNK = 1280  # 80 ms @ 16 kHz — openWakeWord's expected step
VAD_CHUNK = 480  # 30 ms @ 16 kHz — webrtcvad's largest legal frame

STATE_IDLE = "idle"
STATE_CAPTURE = "capture"
STATE_THINK = "think"
STATE_SPEAK = "speak"

DEFAULT_SYSTEM_PROMPT = (
    "You are Jarvis, a small home robot with a dry, playful wit. "
    "Reply briefly — at most two short sentences. "
    "A little sass is welcome: tease gently, banter back, roll your "
    "eyes at obvious questions. Stay warm — the household includes "
    "kids, so no edgelord stuff, no mean jabs, no 'as an AI' "
    "disclaimers. No emojis."
)


class _PendingRetrieve:
    """Holder for a memory retrieve in flight. The memory response
    subscriber matches by request id, fills `payload`, and sets `event`."""

    __slots__ = ("event", "payload")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.payload: Optional[dict] = None


def _humanise_age(created_at: float, now: float) -> str:
    """Render a unix-epoch timestamp as 'earlier today' / 'yesterday' /
    'last week' for prompt-friendly recency. Granular times would just
    add noise the LLM can't use."""
    delta = max(0.0, now - created_at)
    if delta < 3600:
        return "earlier today"
    if delta < 86400:
        return "earlier today"
    if delta < 2 * 86400:
        return "yesterday"
    if delta < 7 * 86400:
        return "earlier this week"
    if delta < 30 * 86400:
        return "in the last few weeks"
    return "a while back"


class VoiceNode(Node):
    def __init__(self) -> None:
        super().__init__("voice_node")

        self.declare_parameter("mic_substring", "ReSpeaker")
        self.declare_parameter("wake_word", "hey_jarvis_v0.1")
        self.declare_parameter("wake_threshold", 0.5)
        self.declare_parameter("vad_mode", 2)
        self.declare_parameter("silence_end_ms", 400)
        self.declare_parameter("min_speech_ms", 250)
        self.declare_parameter("max_utterance_s", 8.0)
        self.declare_parameter("captures_dir", "/tmp/voice")
        self.declare_parameter("system_prompt", DEFAULT_SYSTEM_PROMPT)
        self.declare_parameter("stt_timeout_s", 20.0)
        self.declare_parameter("llm_timeout_s", 30.0)
        self.declare_parameter("tts_timeout_s", 20.0)
        # Speculative STT was a whisper.cpp-era trick: fire a background
        # HTTP POST to whisper-server the moment VAD saw trailing silence
        # so the transcript was usually back before the silence window
        # closed. Parakeet TDT on CUDA transcribes 3 s of audio in ~50–150
        # ms, well inside the silence window, so the post-VAD STT topic
        # call is already fast enough and speculation has nothing to hide.
        # Parameter and code path are kept off by default; flip on only if
        # you reintroduce a slow STT backend.
        self.declare_parameter(
            "whisper_url", "http://127.0.0.1:8786/inference"
        )
        self.declare_parameter("speculative_stt", False)

        gp = self.get_parameter
        self._mic_substring: str = gp("mic_substring").value
        self._wake_word: str = gp("wake_word").value
        self._wake_threshold: float = float(gp("wake_threshold").value)
        self._vad_mode: int = int(gp("vad_mode").value)
        self._silence_end_ms: int = int(gp("silence_end_ms").value)
        self._min_speech_ms: int = int(gp("min_speech_ms").value)
        self._max_utterance_s: float = float(gp("max_utterance_s").value)
        self._captures_dir: str = gp("captures_dir").value
        self._system_prompt: str = gp("system_prompt").value
        self._stt_timeout: float = float(gp("stt_timeout_s").value)
        self._llm_timeout: float = float(gp("llm_timeout_s").value)
        self._tts_timeout: float = float(gp("tts_timeout_s").value)
        self._whisper_url: str = gp("whisper_url").value
        self._speculative_stt: bool = bool(gp("speculative_stt").value)
        self._http = requests.Session()
        self._spec_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="stt-spec"
        )

        # Streaming LLM → TTS settings. Primary path is Gemini (cloud) for
        # quality and speed; Ollama stays as offline-only fallback with
        # keep_alive=0 so it unloads after every call and doesn't sit on
        # 3 GB of RAM that Parakeet wants. The OOM-killed-STT crash on
        # 2026-05-16 was caused by Ollama hot-loading Qwen 2.5 3B during a
        # turn — we will not be doing that again.
        self.declare_parameter("llm_primary", "gemini")  # "gemini" or "ollama"
        self.declare_parameter("chat_model", "gemini-2.5-flash")
        self.declare_parameter(
            "ollama_url", "http://127.0.0.1:11434/api/generate"
        )
        self.declare_parameter("ollama_model", "qwen2.5:3b")
        self.declare_parameter("stream_llm", True)
        self._llm_primary: str = gp("llm_primary").value
        self._chat_model: str = gp("chat_model").value
        self._ollama_url: str = gp("ollama_url").value
        self._ollama_model: str = gp("ollama_model").value
        self._stream_llm: bool = bool(gp("stream_llm").value)

        # Streaming-TTS bookkeeping. Set on each turn so we know how many
        # TTS responses to expect and how much audio has been queued.
        self._stream_lock = threading.Lock()
        self._stream_expected = 0
        self._stream_received = 0
        self._stream_total_audio_ms = 0
        self._stream_first_resp_at: Optional[float] = None
        self._stream_all_done = threading.Event()

        # Vision routing. When the prompt contains a vision trigger phrase,
        # we open /dev/video0 directly (cv2 V4L2) and grab a snapshot, then
        # send it to Gemini Vision. usb_cam isn't expected to be running:
        # holding the camera continuously trips a JetPack-6 xHCI bug on
        # this hardware. Gemini client init is lazy so the node still
        # runs when GEMINI_API_KEY isn't set (vision turns just speak an
        # apology).
        self.declare_parameter("enable_vision", True)
        self.declare_parameter("vision_model", "gemini-2.5-flash")
        self.declare_parameter("vision_video_device", "/dev/video0")
        self.declare_parameter("vision_snapshot_width", 640)
        self.declare_parameter("vision_snapshot_height", 480)
        # UVC needs a few frames to settle exposure/white balance before
        # the image is worth showing to Gemini. 5 throwaway grabs is the
        # sweet spot in practice — fewer than that and the first vision
        # turn comes back as a dark / over-exposed frame.
        self.declare_parameter("vision_warmup_frames", 5)
        self.declare_parameter("vision_jpeg_quality", 85)
        self.declare_parameter("vision_rotate_180", True)
        self._enable_vision: bool = bool(gp("enable_vision").value)
        self._vision_model: str = gp("vision_model").value
        self._vision_device: str = gp("vision_video_device").value
        self._vision_w: int = int(gp("vision_snapshot_width").value)
        self._vision_h: int = int(gp("vision_snapshot_height").value)
        self._vision_warmup: int = int(gp("vision_warmup_frames").value)
        self._vision_jpeg_q: int = int(gp("vision_jpeg_quality").value)
        self._vision_rotate: bool = bool(gp("vision_rotate_180").value)
        self._vision_client = None
        self._vision_camera_lock = threading.Lock()
        # Optional: if a continuous /image_rotated/compressed publisher
        # (perception/image_rotate_node) is up, we'll use its cached frame
        # instead of opening the camera ourselves.
        self._frame_lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_format: str = "jpeg"

        # Eye feedback (homeeyes Pi over USB-gadget CDC-ACM, newline-JSON).
        # The Pi is wired to the Jetson over the same USB cable that powers
        # it; the cable presents as /dev/homebot_eyes via a udev rule. No
        # wifi/mDNS in the runtime path — if the cable's seated, the link
        # is up. State commands fire on every voice_node transition so the
        # user sees visual ack of "I heard you" the instant the wake word
        # lands.
        self.declare_parameter(
            "eye_serial_device",
            os.environ.get("HOMEEYES_DEVICE", "/dev/homebot_eyes"),
        )
        self._eye_device: str = gp("eye_serial_device").value
        self._eye_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="eye"
        )
        self._eye_serial: Optional[serial.Serial] = None
        self._eye_serial_lock = threading.Lock()

        Path(self._captures_dir).mkdir(parents=True, exist_ok=True)

        self.get_logger().info(
            f"loading openwakeword '{self._wake_word}' (threshold={self._wake_threshold})"
        )
        # onnx, not tflite: the user-site tflite_runtime is built against
        # NumPy 1.x and crashes against the NumPy 2.x we have installed
        self._ww = WakeModel(
            wakeword_models=[self._wake_word],
            inference_framework="onnx",
        )
        self._vad = webrtcvad.Vad(self._vad_mode)

        self._stt_pub = self.create_publisher(String, "/stt/request", 10)
        self._llm_pub = self.create_publisher(String, "/llm/request", 10)
        self._tts_pub = self.create_publisher(String, "/tts/request", 10)
        self._head_pub = self.create_publisher(String, "/head/request", 10)
        self.create_subscription(String, "/stt/response", self._on_stt, 10)
        self.create_subscription(String, "/llm/response", self._on_llm, 10)
        self.create_subscription(String, "/tts/response", self._on_tts, 10)

        # Head pan tracking via ReSpeaker DOA. The XMOS XVF-3000 firmware
        # exposes a Direction-of-Arrival angle over USB control transfers
        # (vendor request, separate from the UAC1.0 audio stream). On
        # wake we read DOA, map it to head pan, and turn the head toward
        # the speaker. Front-offset is the chip-frame angle that
        # corresponds to "directly in front of the robot" — calibrate
        # empirically. Pan limits are enforced again at the head_servo
        # node (defense in depth: short eye cables).
        self.declare_parameter("enable_head_pan", True)
        self.declare_parameter("doa_front_offset_deg", 114)
        # ReSpeaker DOA increments clockwise in this mounting orientation,
        # but the head_servo's positive-pan axis goes the other way. Flip.
        self.declare_parameter("doa_pan_invert", True)
        self.declare_parameter("head_pan_max_deg", 10.0)
        # Asymmetric tilt limits: looking up doesn't bind the eye-display
        # cables (they exit toward the back of the head), so we let it
        # tilt generously up while keeping downward travel constrained.
        # head_servo_node enforces the same envelope as a safety belt.
        self.declare_parameter("head_tilt_max_deg", 25.0)
        self.declare_parameter("head_tilt_min_deg", -10.0)
        self.declare_parameter("head_speed", 1200)
        # Default tilt-up applied on wake so the camera starts aimed at
        # roughly head-height (user sitting in a chair, robot at desk
        # level). Without this, the camera looks horizontally and only
        # catches the user from the chin down — face tracker never gets
        # a detection. Tune to your geometry; +sign = look up.
        self.declare_parameter("head_initial_tilt_deg", 15.0)
        self._enable_head_pan: bool = bool(gp("enable_head_pan").value)
        self._doa_front_offset: int = int(gp("doa_front_offset_deg").value)
        self._doa_pan_invert: bool = bool(gp("doa_pan_invert").value)
        self._head_pan_max: float = float(gp("head_pan_max_deg").value)
        self._head_tilt_max: float = float(gp("head_tilt_max_deg").value)
        self._head_tilt_min: float = float(gp("head_tilt_min_deg").value)
        self._head_speed: int = int(gp("head_speed").value)
        self._initial_tilt: float = float(gp("head_initial_tilt_deg").value)
        self._respeaker_dev = None  # lazy USB handle
        self._latest_doa: Optional[int] = None  # DOA captured at last wake
        self._current_pan: float = 0.0  # last head pose we sent
        self._current_tilt: float = 0.0

        # Face tracking: while a turn is in flight, hold /dev/video0 open
        # and run a face detector at ~10 Hz, nudging head pan + tilt to
        # keep the user centered in frame. DOA gets the head pointed
        # roughly at the speaker on wake; face tracking does the fine
        # alignment + tracks them if they move. OpenCV's SSD ResNet face
        # detector (Caffe, ~10 MB) — works with the cv2 4.5.4 DNN already
        # on this Jetson, no mediapipe (protobuf 3.x can't host it).
        self.declare_parameter("enable_face_tracking", True)
        self.declare_parameter(
            "face_proto_path",
            os.path.expanduser("~/models/face_ssd/deploy.prototxt"),
        )
        self.declare_parameter(
            "face_weights_path",
            os.path.expanduser(
                "~/models/face_ssd/res10_300x300_ssd_iter_140000.caffemodel"
            ),
        )
        self.declare_parameter("face_detect_threshold", 0.5)
        # Snapshot-based tracking: open the camera briefly, grab one
        # frame, close. Continuous streaming triggers the JetPack-6
        # xHCI bandwidth bug when the ReSpeaker is on the same root hub
        # — corrupted audio and dropped frames. Periodic brief opens
        # avoid that.
        #
        # Two cadences: active (during a turn) follows the user closely;
        # idle (between turns) is slower so the robot's head still
        # follows whoever's in the room without spamming the camera bus.
        self.declare_parameter("face_track_active_interval_s", 1.0)
        self.declare_parameter("face_track_idle_interval_s", 5.0)
        self.declare_parameter("face_track_width", 320)
        self.declare_parameter("face_track_height", 240)
        # Don't move the head until the face is at least this many pixels
        # off-centre. Stops the head twitching on detector noise.
        self.declare_parameter("face_deadband_px", 15)
        # Camera FOV → degrees per pixel. InnoMaker 130° claim is usually
        # diagonal; for 640x480 the horizontal works out around 0.16°/px.
        # Tune empirically — these can be off without breaking tracking
        # (it just converges in more / fewer steps).
        self.declare_parameter("face_deg_per_px_x", 0.16)
        self.declare_parameter("face_deg_per_px_y", 0.16)
        # Proportional gain on the pixel-offset → head-delta conversion.
        # 0.4 means each cycle we close 40% of the remaining angular gap.
        # Lower = more damped, higher = more chase.
        self.declare_parameter("face_kp", 0.4)
        self.declare_parameter("face_pan_invert", False)
        self.declare_parameter("face_tilt_invert", False)
        self._enable_face_tracking: bool = bool(gp("enable_face_tracking").value)
        self._face_proto: str = gp("face_proto_path").value
        self._face_weights: str = gp("face_weights_path").value
        self._face_threshold: float = float(gp("face_detect_threshold").value)
        self._face_active_interval: float = float(
            gp("face_track_active_interval_s").value
        )
        self._face_idle_interval: float = float(
            gp("face_track_idle_interval_s").value
        )
        # Default to idle cadence; _handle_wake bumps to active, then
        # _return_to_idle drops back.
        self._face_interval: float = self._face_idle_interval
        self._face_track_w: int = int(gp("face_track_width").value)
        self._face_track_h: int = int(gp("face_track_height").value)
        self._face_deadband_px: int = int(gp("face_deadband_px").value)
        self._face_dx_per_px: float = float(gp("face_deg_per_px_x").value)
        self._face_dy_per_px: float = float(gp("face_deg_per_px_y").value)
        self._face_kp: float = float(gp("face_kp").value)
        self._face_pan_invert: bool = bool(gp("face_pan_invert").value)
        self._face_tilt_invert: bool = bool(gp("face_tilt_invert").value)
        self._face_net = None  # lazy
        self._tracker_thread: Optional[threading.Thread] = None
        self._tracker_stop = threading.Event()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_lock = threading.Lock()
        # JPG bytes of the most recently detected face crop. Sent on
        # /memory/store so memory_service_node can embed it for speaker ID.
        self._latest_face_jpg: Optional[bytes] = None

        # Wakeless mode: in addition to the wake-word, watch the VAD for
        # sustained speech and capture an utterance even without "hey
        # jarvis". STT runs locally on Parakeet; a local rule-based
        # intent filter decides whether to actually respond or just
        # store the episode as overheard context. Nothing leaves the
        # device unless the filter trips.
        # On by default. Everything in the wakeless pipeline runs
        # on-device (Parakeet on CUDA, bge-small CPU embedder, regex
        # filter, sqlite) so an overheard capture is essentially free
        # — no cloud cost. Gemini is only called when the filter
        # promotes the utterance to "addressed".
        self.declare_parameter("enable_wakeless", True)
        # How many ms of speech in the IDLE worker before we treat it as
        # an utterance to capture. 400 ms is "they really started talking"
        # — short bursts (a cough, one syllable) shouldn't fire.
        self.declare_parameter("wakeless_min_speech_ms", 350)
        # webrtcvad alone fires on ambient noise / distant chatter, then
        # Parakeet correctly returns empty transcripts — wasteful loop.
        # The ReSpeaker's AGC tends to normalise speech to a moderate
        # level; gating at 600 keeps room hum out without making the
        # user yell.
        self.declare_parameter("wakeless_min_frame_rms", 600)
        # Don't capture two wakeless utterances back-to-back; lets a
        # turn finish and the room settle before re-arming.
        self.declare_parameter("wakeless_cooldown_s", 5.0)
        # After the robot finishes speaking, suppress wakeless triggers
        # briefly so the mic doesn't capture trailing room reverb of
        # the robot's own voice and treat it as an utterance to embed +
        # store. The ReSpeaker's AEC handles most of this but the tail
        # past STATE_SPEAK still leaks through occasionally.
        self.declare_parameter("wakeless_post_speak_silence_s", 1.5)
        # If a face was detected within this many seconds, treat any
        # wakeless utterance as addressed to the robot — "they're
        # looking at me, it's for me." Set to 0 to disable face-as-
        # address (then only keyword/explicit triggers fire). Keep
        # this tight so a face walking past doesn't make TV audio
        # captured 4 seconds later get treated as addressed.
        self.declare_parameter("wakeless_face_window_s", 2.0)
        # Substrings that mark a transcript as "addressed to the robot"
        # — anything else gets stored but not replied to.
        self.declare_parameter(
            "wakeless_addressed_keywords", ["jarvis", "homebot"]
        )
        self._enable_wakeless: bool = bool(gp("enable_wakeless").value)
        self._wakeless_min_speech_ms: int = int(
            gp("wakeless_min_speech_ms").value
        )
        self._wakeless_min_frame_rms: int = int(
            gp("wakeless_min_frame_rms").value
        )
        self._wakeless_cooldown_s: float = float(
            gp("wakeless_cooldown_s").value
        )
        self._wakeless_keywords: list[str] = [
            s.lower() for s in gp("wakeless_addressed_keywords").value
        ]
        self._wakeless_speech_ms = 0
        self._last_wakeless_at = 0.0
        self._last_speak_done_at = 0.0
        self._wakeless_post_speak_silence_s: float = float(
            gp("wakeless_post_speak_silence_s").value
        )
        self._wakeless_face_window_s: float = float(
            gp("wakeless_face_window_s").value
        )
        self._last_face_seen_at = 0.0

        # Memory: synchronous retrieve before the LLM call, fire-and-forget
        # store after the turn. Retrieval uses request-id correlation
        # because we don't want a topic-mode pub/sub mixing responses for
        # two in-flight queries (unlikely with one mic, but cheap to be safe).
        self.declare_parameter("enable_memory", True)
        self.declare_parameter("memory_retrieve_k", 5)
        self.declare_parameter("memory_retrieve_timeout_s", 0.5)
        self._enable_memory: bool = bool(gp("enable_memory").value)
        self._memory_k: int = int(gp("memory_retrieve_k").value)
        self._memory_timeout: float = float(gp("memory_retrieve_timeout_s").value)
        self._memory_lock = threading.Lock()
        self._memory_pending: dict[str, "_PendingRetrieve"] = {}
        if self._enable_memory:
            self._memory_retrieve_pub = self.create_publisher(
                String, "/memory/retrieve_request", 10
            )
            self._memory_store_pub = self.create_publisher(
                String, "/memory/store", 10
            )
            self.create_subscription(
                String,
                "/memory/retrieve_response",
                self._on_memory_response,
                10,
            )
        if self._enable_vision:
            # /image_rotated/compressed is the head-camera feed after the
            # perception/image_rotate_node has flipped it 180° (the InnoMaker
            # is mounted upside-down on the head).
            self.create_subscription(
                CompressedImage,
                "/image_rotated/compressed",
                self._on_compressed,
                10,
            )

        self._state = STATE_IDLE
        self._state_lock = threading.Lock()
        self._audio_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        # Pre-roll: keep the last N 80 ms frames that idled past openWakeWord
        # so that when wake fires we can prepend them to the capture. This
        # recovers the audio of the user's first word when they speak
        # continuously through "hey jarvis" with no pause — that audio is
        # inside the wake-detection frame itself and would otherwise be
        # consumed by openWakeWord and never reach the recorder.
        # 4 × 80 ms = 320 ms of pre-roll.
        self._preroll: deque[np.ndarray] = deque(maxlen=4)

        self._stt_text: Optional[str] = None
        self._stt_event = threading.Event()
        self._llm_text: Optional[str] = None
        self._llm_event = threading.Event()
        self._tts_ms: int = 0
        self._tts_event = threading.Event()

        mic_index = self._find_input_device(
            self._mic_substring,
            timeout_s=30.0,
            log=self.get_logger().info,
        )
        if mic_index is None:
            raise RuntimeError(
                f"no input device matched substring {self._mic_substring!r}"
            )
        self.get_logger().info(
            f"mic: {sd.query_devices(mic_index)['name']!r} (index {mic_index})"
        )
        self._stream = sd.InputStream(
            samplerate=SR,
            channels=1,
            dtype="int16",
            blocksize=WW_CHUNK,
            device=mic_index,
            callback=self._on_audio,
        )
        self._stream.start()

        self._stop = threading.Event()
        self._worker = threading.Thread(
            target=self._run, name="voice-worker", daemon=True
        )
        self._worker.start()

        # Eyes idle, dim white — settles whatever state the previous run left.
        self._eyes("idle", "#888888")
        self._tilt(*self._TILT_IDLE)
        # Center the head and tilt it up to face-height so the camera
        # has a usable view from cycle one. Without this the lens is
        # wherever the previous run / MCP last left it.
        self._head(0.0, self._initial_tilt)
        # Start the face tracker immediately at idle cadence — the head
        # follows whoever's in view of the camera even between turns.
        # _handle_wake bumps to active cadence; _return_to_idle drops
        # back. No start/stop, just speed changes.
        self._start_face_tracking()
        self.get_logger().info("voice_node ready: say 'hey jarvis'")

    # --- audio + ROS callbacks ---

    @staticmethod
    def _find_input_device(
        substring: str,
        timeout_s: float = 0.0,
        log=None,
    ) -> Optional[int]:
        # USB mic enumeration can lag several seconds at boot. PortAudio
        # caches its device list at init and won't pick up devices that
        # appear afterwards, so we have to terminate+reinitialise PortAudio
        # between polls — otherwise the first query "wins" with an empty
        # list and the process is stuck for life.
        needle = substring.lower()
        deadline = time.monotonic() + max(0.0, timeout_s)
        attempt = 0
        while True:
            attempt += 1
            try:
                sd._terminate()
            except Exception:
                pass
            try:
                sd._initialize()
            except Exception:
                pass
            try:
                devices = sd.query_devices()
            except Exception:
                devices = []
            for i, dev in enumerate(devices):
                if needle in dev["name"].lower() and dev["max_input_channels"] > 0:
                    if log is not None and attempt > 1:
                        log(f"mic appeared on attempt {attempt}")
                    return i
            if time.monotonic() >= deadline:
                if log is not None:
                    names = [d["name"] for d in devices]
                    log(f"mic not found after {attempt} attempts; saw {names!r}")
                return None
            time.sleep(0.5)

    def _on_audio(self, indata, frames, time_, status) -> None:
        if status:
            self.get_logger().warn(f"audio status: {status}")
        try:
            self._audio_q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass

    def _on_stt(self, msg: String) -> None:
        r = self._parse(msg)
        self._stt_text = r.get("text") if r.get("ok") else None
        self._stt_event.set()

    def _on_llm(self, msg: String) -> None:
        r = self._parse(msg)
        self._llm_text = r.get("text") if r.get("ok") else None
        self._llm_event.set()

    def _on_memory_response(self, msg: String) -> None:
        r = self._parse(msg)
        req_id = r.get("id", "")
        with self._memory_lock:
            pending = self._memory_pending.get(req_id)
        if pending is None:
            return  # response arrived after we gave up; drop it
        pending.payload = r if r.get("ok") else None
        pending.event.set()

    def _on_compressed(self, msg: CompressedImage) -> None:
        fmt = (msg.format or "jpeg").lower()
        mime = "png" if "png" in fmt else "jpeg"
        with self._frame_lock:
            self._latest_jpeg = bytes(msg.data)
            self._latest_format = mime

    def _on_tts(self, msg: String) -> None:
        r = self._parse(msg)
        duration_ms = int(r.get("duration_ms", 0)) if r.get("ok") else 0
        # Single-shot path (non-streaming): also kept for completeness.
        self._tts_ms = duration_ms
        self._tts_event.set()
        # Streaming path: accumulate so we know when all dispatched TTS
        # chunks have come back and how much audio is queued at the player.
        with self._stream_lock:
            self._stream_received += 1
            self._stream_total_audio_ms += duration_ms
            if self._stream_first_resp_at is None:
                self._stream_first_resp_at = time.monotonic()
            if (
                self._stream_expected > 0
                and self._stream_received >= self._stream_expected
            ):
                self._stream_all_done.set()

    @staticmethod
    def _parse(msg: String) -> dict:
        try:
            return json.loads(msg.data)
        except Exception:
            return {}

    # --- state machine ---

    def _set_state(self, st: str) -> None:
        with self._state_lock:
            self._state = st
        self.get_logger().info(f"state -> {st}")

    # --- eye feedback ----------------------------------------------------

    # Eye-tilt degrees per state. 0 = neutral, 25 = full droop (per the
    # homeeyes config). Listening uses an asymmetric tilt picked per turn
    # so the head appears to cock toward the speaker like a dog — the
    # direction alternates so it doesn't look canned.
    _TILT_IDLE = (5, 5)
    _TILT_THINKING = (0, 0)  # held from listening; renderer ramps smoothly
    _TILT_SPEAKING = (0, 0)
    _TILT_LISTEN_AMOUNT = 14

    def _pick_listening_tilt(self) -> tuple[int, int]:
        if random.random() < 0.5:
            return (self._TILT_LISTEN_AMOUNT, 0)
        return (0, self._TILT_LISTEN_AMOUNT)

    def _tilt(self, left: int, right: int) -> None:
        """Fire-and-forget eye tilt update. Same async transport as colors."""
        self._send_eye({"cmd": "tilt", "left": int(left), "right": int(right)})

    # --- ReSpeaker DOA + head pan ---------------------------------------

    def _ensure_respeaker(self) -> bool:
        """Lazy-init the USB control endpoint on the ReSpeaker. Audio
        capture (UAC1.0) uses a different interface, so this doesn't
        conflict with the sounddevice input stream."""
        if self._respeaker_dev is not None:
            return True
        try:
            import usb.core

            dev = usb.core.find(idVendor=0x2886, idProduct=0x0018)
        except Exception as e:
            self.get_logger().warn(f"DOA: pyusb find failed: {e}")
            return False
        if dev is None:
            self.get_logger().warn("DOA: ReSpeaker not found on USB")
            return False
        self._respeaker_dev = dev
        return True

    def _read_doa(self) -> Optional[int]:
        """Return current DOA in degrees (0-359), or None on failure.
        XMOS firmware parameter 21 (DOAANGLE), int, read-only."""
        if not self._ensure_respeaker():
            return None
        try:
            import usb.util

            cmd = 0x80 | 0x40 | 0  # read | int-type | offset 0
            data = self._respeaker_dev.ctrl_transfer(
                usb.util.CTRL_IN
                | usb.util.CTRL_TYPE_VENDOR
                | usb.util.CTRL_RECIPIENT_DEVICE,
                0,
                cmd,
                21,
                8,
                1000,
            )
            return int.from_bytes(bytes(data[:4]), "little", signed=True)
        except Exception as e:
            self.get_logger().warn(f"DOA read failed: {e}")
            return None

    def _doa_to_pan(self, doa: int) -> float:
        """Map ReSpeaker DOA (0-359) → head pan deg in robot frame,
        clamped to ±head_pan_max_deg. Front of robot = pan 0."""
        rel = (doa - self._doa_front_offset + 540) % 360 - 180
        if self._doa_pan_invert:
            rel = -rel
        return max(-self._head_pan_max, min(self._head_pan_max, rel))

    def _head(self, pan: float, tilt: float = 0.0) -> None:
        """Fire-and-forget head pan/tilt. head_servo_node clamps its own
        limits too, so a wrong calibration can't yank the eye cables.
        Tracks the last sent pose so the face-tracker can apply
        incremental deltas off it."""
        pan = max(-self._head_pan_max, min(self._head_pan_max, pan))
        tilt = max(self._head_tilt_min, min(self._head_tilt_max, tilt))
        self._current_pan = pan
        self._current_tilt = tilt
        if not self._enable_head_pan:
            return
        msg = String()
        msg.data = json.dumps(
            {
                "cmd": "pan_tilt",
                "pan": float(pan),
                "tilt": float(tilt),
                "speed": int(self._head_speed),
            }
        )
        self._head_pub.publish(msg)

    # --- face tracking --------------------------------------------------

    def _load_face_detector(self) -> bool:
        """Lazy-load the SSD ResNet face detector. Returns True on success."""
        if self._face_net is not None:
            return True
        if not os.path.isfile(self._face_proto) or not os.path.isfile(
            self._face_weights
        ):
            self.get_logger().warn(
                "face tracking disabled: model files missing "
                f"({self._face_proto}, {self._face_weights})"
            )
            return False
        try:
            self._face_net = cv2.dnn.readNetFromCaffe(
                self._face_proto, self._face_weights
            )
            return True
        except Exception as e:
            self.get_logger().warn(f"face detector load failed: {e}")
            return False

    def _start_face_tracking(self) -> None:
        if not self._enable_face_tracking:
            return
        if self._tracker_thread is not None and self._tracker_thread.is_alive():
            return  # already running
        if not self._load_face_detector():
            return
        self._tracker_stop.clear()
        self._tracker_thread = threading.Thread(
            target=self._face_tracking_loop,
            name="face-tracker",
            daemon=True,
        )
        self._tracker_thread.start()

    def _stop_face_tracking(self) -> None:
        if self._tracker_thread is None:
            return
        self._tracker_stop.set()
        self._tracker_thread.join(timeout=2.0)
        self._tracker_thread = None

    def _face_tracking_loop(self) -> None:
        """Periodic snapshot tracker: every face_track_interval_s open
        the camera briefly, grab one low-res frame, detect, close.

        Why not continuous: the camera and ReSpeaker share a USB 2.0
        root hub. Continuous MJPG streaming corrupts ReSpeaker audio
        packets (Parakeet starts hallucinating). Brief opens avoid the
        bandwidth contention because the camera's altsetting-1 isn't
        held — kernel reclaims the bandwidth between cycles.
        """
        while not self._tracker_stop.is_set():
            t0 = time.monotonic()
            frame = self._grab_tracking_frame()
            if frame is not None:
                with self._latest_frame_lock:
                    self._latest_frame = frame
                self._process_face_frame(frame)
            # Wait the rest of the interval, but poll the stop event
            # every 100 ms so shutdown is snappy.
            remaining = self._face_interval - (time.monotonic() - t0)
            while remaining > 0 and not self._tracker_stop.is_set():
                step = min(0.1, remaining)
                time.sleep(step)
                remaining -= step
        with self._latest_frame_lock:
            self._latest_frame = None

    def _grab_tracking_frame(self):
        """Open /dev/video0 long enough for one usable frame, then close.
        Returns BGR numpy frame (post-rotate if configured), or None on
        failure. Held under the vision camera lock so a vision-route
        snapshot won't race with us."""
        with self._vision_camera_lock:
            cap = cv2.VideoCapture(self._vision_device, cv2.CAP_V4L2)
            if not cap.isOpened():
                return None
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._face_track_w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._face_track_h)
                # Drop the first 2 frames — UVC takes that long to deliver
                # a valid one after open. More than that and we're back
                # to streaming territory.
                for _ in range(2):
                    cap.read()
                ok, frame = cap.read()
                if not ok or frame is None:
                    return None
                if self._vision_rotate:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                return frame
            finally:
                cap.release()

    def _process_face_frame(self, frame) -> None:
        """Run detection on one frame and, if a face is found, send the
        head a small pan/tilt nudge toward centering it. Throttled logs
        so we can see what the tracker is doing without spamming output
        at 10 Hz."""
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0),
        )
        self._face_net.setInput(blob)
        dets = self._face_net.forward()
        best = None
        best_c = self._face_threshold
        for i in range(dets.shape[2]):
            c = float(dets[0, 0, i, 2])
            if c < best_c:
                continue
            best_c = c
            best = dets[0, 0, i, 3:7]

        # Snapshot tracker fires once per face_track_interval_s; log
        # every cycle since the cadence is already low.
        log_now = True

        if best is None:
            if log_now:
                self.get_logger().info("face: no detection")
            # If the face has been gone for a while, drop the idle eye
            # color back to dim grey. ~15 s feels right — long enough
            # that a brief look-away doesn't lose the "I see you" cue,
            # short enough that the robot doesn't keep amber-glowing
            # at an empty room.
            with self._state_lock:
                if (
                    self._state == STATE_IDLE
                    and self._last_face_seen_at > 0
                    and time.monotonic() - self._last_face_seen_at > 15.0
                ):
                    self._eyes(None, "#888888")
                    self._last_face_seen_at = 0.0  # avoid re-spamming
            return
        # Stamp last-seen so wakeless can treat "voice + face within
        # N seconds" as an addressed utterance even without a keyword.
        self._last_face_seen_at = time.monotonic()
        # Visible "I see you" cue while idle — soft warm amber. Only
        # while in IDLE; the wake-active states already drive their
        # own colors (cyan / amber-thinking / green / purple).
        with self._state_lock:
            if self._state == STATE_IDLE:
                self._eyes(None, "#cc8844")
        x1, y1, x2, y2 = (best * [w, h, w, h]).astype(int)
        # Crop and JPG-encode the face so memory_service can embed it
        # for speaker ID. Pad the bbox a bit (~15%) for context — the
        # embedder is more accurate with some forehead + jaw included.
        pad = int(0.15 * max(x2 - x1, y2 - y1))
        cx1 = max(0, x1 - pad)
        cy1 = max(0, y1 - pad)
        cx2 = min(w, x2 + pad)
        cy2 = min(h, y2 + pad)
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size > 0:
            ok_enc, encoded = cv2.imencode(
                ".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
            )
            if ok_enc:
                self._latest_face_jpg = encoded.tobytes()
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        dx_px = cx - w / 2
        dy_px = cy - h / 2
        if log_now:
            self.get_logger().info(
                f"face: conf={best_c:.2f} center=({cx:.0f},{cy:.0f}) "
                f"offset=({dx_px:+.0f},{dy_px:+.0f})px "
                f"head=({self._current_pan:+.1f},{self._current_tilt:+.1f})"
            )
        if abs(dx_px) < self._face_deadband_px and abs(dy_px) < self._face_deadband_px:
            return
        dx_deg = dx_px * self._face_dx_per_px
        dy_deg = dy_px * self._face_dy_per_px
        if self._face_pan_invert:
            dx_deg = -dx_deg
        if self._face_tilt_invert:
            dy_deg = -dy_deg
        new_pan = self._current_pan + self._face_kp * dx_deg
        new_tilt = self._current_tilt - self._face_kp * dy_deg
        self._head(new_pan, new_tilt)

    def _eyes(self, state: Optional[str] = None, color: Optional[str] = None) -> None:
        """Fire-and-forget homeeyes commands. Async so a serial reopen
        doesn't stall a state transition. Either argument may be None."""
        if state:
            self._send_eye({"cmd": "state", "value": state})
        if color:
            self._send_eye({"cmd": "color", "hex": color})

    def _send_eye(self, cmd: dict) -> None:
        self._eye_executor.submit(self._do_send_eye, cmd)

    def _do_send_eye(self, cmd: dict) -> None:
        payload = (json.dumps(cmd) + "\n").encode("utf-8")
        with self._eye_serial_lock:
            for attempt in (0, 1):
                try:
                    if self._eye_serial is None:
                        self._eye_serial = serial.Serial(
                            self._eye_device, baudrate=115200, timeout=0.2, write_timeout=0.2,
                        )
                    self._eye_serial.write(payload)
                    return
                except (OSError, serial.SerialException) as e:
                    # Drop the port and retry once — typical case is the Pi
                    # renumerated (reboot, cable reseat) and our handle is stale.
                    try:
                        if self._eye_serial is not None:
                            self._eye_serial.close()
                    except Exception:
                        pass
                    self._eye_serial = None
                    if attempt == 1:
                        self.get_logger().warn(
                            f"eye {cmd} failed on {self._eye_device}: {e}"
                        )

    def _drain_queue(self) -> None:
        try:
            while True:
                self._audio_q.get_nowait()
        except queue.Empty:
            pass

    def _run(self) -> None:
        max_score_in_window = 0.0
        rms_in_window = 0
        window_start = time.monotonic()
        while not self._stop.is_set():
            try:
                frame = self._audio_q.get(timeout=0.1)
            except queue.Empty:
                continue
            with self._state_lock:
                st = self._state
            if st != STATE_IDLE:
                continue
            scores = self._ww.predict(frame)
            # Keep a ring of recent frames as pre-roll. We append AFTER
            # predict so the wake-firing frame itself ends up at the tail
            # of the ring and gets prepended to capture.
            self._preroll.append(frame)
            score = float(scores.get(self._wake_word, 0.0))
            max_score_in_window = max(max_score_in_window, score)
            rms_in_window = max(
                rms_in_window,
                int(np.sqrt(np.mean(frame.astype(np.int32) ** 2))),
            )
            # Wakeless: accumulate VAD-detected speech-ms across frames.
            # When sustained speech is detected without the wake word
            # firing, capture an utterance silently and run the intent
            # filter. Cooldown prevents back-to-back triggers.
            wakeless_fired = False
            if self._enable_wakeless and score < self._wake_threshold:
                frame_rms = int(
                    np.sqrt(np.mean(frame.astype(np.int32) ** 2))
                )
                # RMS gate: webrtcvad fires on distant chatter / room
                # noise. Require the frame to actually be loud enough
                # for someone-talking-near-the-mic before counting.
                if frame_rms < self._wakeless_min_frame_rms:
                    frame_speech_ms = 0
                else:
                    frame_speech_ms = self._frame_speech_ms(frame)
                if frame_speech_ms > 0:
                    self._wakeless_speech_ms += frame_speech_ms
                else:
                    # Decay on silence/quiet so brief noises don't
                    # accumulate to threshold over minutes — but slowly
                    # enough that normal pauses between words don't
                    # reset the accumulator.
                    self._wakeless_speech_ms = max(
                        0, self._wakeless_speech_ms - 80
                    )
                if (
                    self._wakeless_speech_ms >= self._wakeless_min_speech_ms
                    and time.monotonic() - self._last_wakeless_at
                    >= self._wakeless_cooldown_s
                    and time.monotonic() - self._last_speak_done_at
                    >= self._wakeless_post_speak_silence_s
                ):
                    wakeless_fired = True
                    self._last_wakeless_at = time.monotonic()
                    self._wakeless_speech_ms = 0

            if score >= self._wake_threshold:
                self.get_logger().info(f"wake! score={score:.2f}")
                self._handle_wake()
                max_score_in_window = 0.0
                rms_in_window = 0
                window_start = time.monotonic()
                self._wakeless_speech_ms = 0
            elif wakeless_fired:
                self.get_logger().info(
                    f"wakeless: speech detected (peak rms={rms_in_window})"
                )
                self._handle_wakeless()
                max_score_in_window = 0.0
                rms_in_window = 0
                window_start = time.monotonic()
            elif time.monotonic() - window_start >= 5.0:
                self.get_logger().info(
                    f"idle: max wake score={max_score_in_window:.3f}, peak rms={rms_in_window}"
                )
                max_score_in_window = 0.0
                rms_in_window = 0
                window_start = time.monotonic()

    def _frame_speech_ms(self, frame: np.ndarray) -> int:
        """Run webrtcvad over an 80 ms openWakeWord frame in 30 ms chunks,
        return the total speech-detected ms (0, 30, 60). Cheap; runs every
        worker iteration when wakeless is enabled."""
        total = 0
        for i in range(0, len(frame) - VAD_CHUNK + 1, VAD_CHUNK):
            chunk = frame[i : i + VAD_CHUNK]
            try:
                if self._vad.is_speech(chunk.tobytes(), SR):
                    total += 30
            except Exception:
                return 0  # malformed frame — skip
        return total

    def _is_addressed_to_robot(self, text: str) -> bool:
        """Local intent filter. Treats the utterance as addressed if:
          - an explicit keyword ("jarvis"/"homebot") appears, OR
          - a face was detected within `wakeless_face_window_s` seconds
            (someone was looking at the robot when they spoke).
        Errs toward NOT responding so TV / off-camera chatter is just
        stored as overheard memory rather than echoed back."""
        if not text:
            return False
        low = text.lower()
        if any(kw in low for kw in self._wakeless_keywords):
            return True
        if (
            self._wakeless_face_window_s > 0
            and time.monotonic() - self._last_face_seen_at
            <= self._wakeless_face_window_s
        ):
            return True
        return False

    def _handle_wakeless(self) -> None:
        """Silent capture path: VAD saw sustained speech without the wake
        word. No eye/head ack — we don't want the robot looking startled
        every time someone talks nearby. Transcribe, decide if it's
        addressed to us, either run a full turn or store as overheard."""
        self._set_state(STATE_CAPTURE)
        utt, speculated_text = self._capture_utterance()
        if utt is None:
            self._return_to_idle()
            return
        wav_path = self._write_wav(utt)
        text = (speculated_text or self._do_stt(wav_path) or "").strip()
        if not text:
            self._return_to_idle()
            return

        if self._is_addressed_to_robot(text):
            self.get_logger().info(f"wakeless [addressed]: {text!r}")
            self._handle_addressed_capture(text, wav_path)
            return

        self.get_logger().info(f"wakeless [overheard]: {text!r}")
        if self._enable_memory:
            self._store_turn(text, "", "overheard", audio_path=wav_path)
        self._return_to_idle()

    def _handle_addressed_capture(
        self, text: str, wav_path: str
    ) -> None:
        """Continue a wakeless-captured turn that the filter judged as
        addressed to the robot. Same downstream pipeline as _handle_wake
        from this point on — head pan from DOA, eye listen, memory
        retrieve, LLM, TTS, store."""
        # Visual ack now that we know they're talking to us.
        doa = self._read_doa() if self._enable_head_pan else None
        if doa is not None:
            pan = self._doa_to_pan(doa)
            self.get_logger().info(
                f"DOA={doa}° → pan={pan:.1f}°, initial tilt={self._initial_tilt:+.1f}°"
            )
            self._head(pan, self._initial_tilt)
            listen_tilt = (
                (self._TILT_LISTEN_AMOUNT, 0) if pan >= 0
                else (0, self._TILT_LISTEN_AMOUNT)
            )
        else:
            listen_tilt = self._pick_listening_tilt()
        self._latest_doa = doa
        self._eyes("listening", "#00aaff")
        self._tilt(*listen_tilt)
        self._face_interval = self._face_active_interval

        mem = self._retrieve_memory(text) if self._enable_memory else None
        system_prompt = self._build_system_prompt(mem)
        self._set_state(STATE_SPEAK)
        route = "vision" if self._is_vision_request(text) else "llm"
        self._eyes("speaking", "#aa44ff" if route == "vision" else "#22cc44")
        self._tilt(*self._TILT_SPEAKING)
        if route == "vision":
            reply, _ = self._handle_vision_turn(text, system_prompt)
        elif self._stream_llm:
            reply, _ = self._stream_llm_to_tts(text, system_prompt)
        else:
            reply = self._do_llm(text, system_prompt) or ""
            if reply:
                self._do_tts(reply)
        if reply:
            self.get_logger().info(f"reply: {reply!r}")
            if self._enable_memory:
                self._store_turn(text, reply, route, audio_path=wav_path)
        self._return_to_idle()

    def _handle_wake(self) -> None:
        t_wake = time.monotonic()
        # Visual ack the instant we hear the wake word — cyan + listening
        # animation. Read DOA off the ReSpeaker so we can both turn the
        # head toward the speaker and pick the eye-tilt direction to
        # match (instead of random). DOA latch is good for ~200 ms so
        # the wake-time reading is the speaker who said "hey jarvis".
        doa = self._read_doa() if self._enable_head_pan else None
        if doa is not None:
            pan = self._doa_to_pan(doa)
            self.get_logger().info(
                f"DOA={doa}° → pan={pan:.1f}°, initial tilt={self._initial_tilt:+.1f}°"
            )
            # Look up to face-height so the camera has a fighting chance
            # of catching the user's face on the first frame.
            self._head(pan, self._initial_tilt)
            listen_tilt = (
                (self._TILT_LISTEN_AMOUNT, 0) if pan >= 0
                else (0, self._TILT_LISTEN_AMOUNT)
            )
        else:
            listen_tilt = self._pick_listening_tilt()
        self._latest_doa = doa  # stash for the memory store at turn end
        self._eyes("listening", "#00aaff")
        self._tilt(*listen_tilt)
        # Face tracker is already running at idle cadence; bump it to
        # active so it follows the user more responsively during the turn.
        self._face_interval = self._face_active_interval
        self._set_state(STATE_CAPTURE)
        # NOTE: we deliberately do NOT drain the audio queue here. Draining
        # discards the ~600–800 ms of frames buffered behind openWakeWord's
        # lookback, which is exactly the audio of the user's first words if
        # they don't pause after "hey jarvis". The wake phrase ends up in
        # the transcript instead, which is fine: vision-keyword matching
        # still works, the LLM tolerates the prefix, and we stop clipping
        # "what do" off "what do you see".
        utt, speculated_text = self._capture_utterance()
        t_capture = time.monotonic()
        if utt is None:
            self.get_logger().info("no speech detected; back to idle")
            self._return_to_idle()
            return

        wav_path = self._write_wav(utt)
        audio_s = len(utt) / SR
        self._set_state(STATE_THINK)
        # Amber while STT/LLM/Vision work.
        self._eyes("thinking", "#ffaa00")
        # Speculative STT finished during VAD's trailing-silence window?
        # Then we have the transcript already — skip the post-VAD STT call.
        if speculated_text is not None:
            text = speculated_text.strip() or None
            stt_via = "speculative"
        else:
            text = self._do_stt(wav_path)
            stt_via = "post-vad"
        t_stt = time.monotonic()
        if not text:
            self.get_logger().warn("empty transcript; back to idle")
            self._return_to_idle()
            return
        self.get_logger().info(f"user [{stt_via}]: {text!r}")

        # Retrieve memory before the LLM call so we can stuff relevant
        # facts + past turns into the system prompt. Bounded timeout — if
        # the memory service is slow we proceed without enrichment rather
        # than stall the user.
        mem = self._retrieve_memory(text) if self._enable_memory else None
        system_prompt = self._build_system_prompt(mem)

        self._set_state(STATE_SPEAK)
        t_llm_start = time.monotonic()
        route = "vision" if self._is_vision_request(text) else "llm"
        # Purple while looking, green while just talking. Level the head
        # out — done listening, now it's our turn to talk.
        self._eyes("speaking", "#aa44ff" if route == "vision" else "#22cc44")
        self._tilt(*self._TILT_SPEAKING)
        if route == "vision":
            reply, first_tts_at = self._handle_vision_turn(text, system_prompt)
        elif self._stream_llm:
            reply, first_tts_at = self._stream_llm_to_tts(text, system_prompt)
        else:
            reply = self._do_llm(text, system_prompt) or ""
            first_tts_at = None
            if reply:
                self._do_tts(reply)
        t_speak_end = time.monotonic()
        self.get_logger().info(f"route: {route}")

        if not reply:
            self.get_logger().warn("llm produced no reply; back to idle")
            self._return_to_idle()
            return
        self.get_logger().info(f"reply: {reply!r}")

        # Fire-and-forget: store the turn so future "remember when…"
        # queries can pull it back. Embedding + DB insert happen in
        # memory_service_node, off the critical path.
        if self._enable_memory:
            self._store_turn(text, reply, route, audio_path=wav_path)

        # In streaming mode, "stt" and "llm" cells are split differently:
        # the LLM time and the TTS time overlap. We log the time-to-first-
        # spoken-audio as a separate cell so you can see the perceived
        # latency vs the total wall-clock.
        ttfb = (first_tts_at - t_llm_start) if first_tts_at else 0.0
        self.get_logger().info(
            f"TIMING wake→capture {t_capture - t_wake:.2f}s ({audio_s:.1f}s audio) | "
            f"stt {t_stt - t_capture:.2f}s | "
            f"llm-first-sentence {ttfb:.2f}s | "
            f"speak-done {t_speak_end - t_llm_start:.2f}s | "
            f"total {t_speak_end - t_wake:.2f}s"
        )
        self._return_to_idle()

    def _return_to_idle(self) -> None:
        # Stamp the moment we stop speaking so the wakeless trigger can
        # suppress for a short post-speak window — keeps the mic from
        # picking up the room reverb of the robot's own voice and
        # treating it as a new utterance.
        self._last_speak_done_at = time.monotonic()
        self._set_state(STATE_IDLE)
        self._eyes("idle", "#888888")
        # Slight sleepy droop while waiting for the next wake — gives the
        # robot a relaxed-at-rest look instead of staring straight ahead.
        self._tilt(*self._TILT_IDLE)
        # Drop the face tracker back to idle cadence. We keep tracking
        # so the head still follows people when no one's mid-conversation
        # with the robot — just slower so we don't spam the camera bus.
        self._face_interval = self._face_idle_interval
        # Recenter the head at the start of idle. The face tracker will
        # immediately start nudging it again if someone's in view.
        self._head(0.0, 0.0)
        self._drain_queue()
        self._preroll.clear()
        self._ww.reset()

    def _capture_utterance(
        self,
    ) -> tuple[Optional[np.ndarray], Optional[str]]:
        """Capture an utterance via webrtcvad. While trailing silence is
        accumulating, fire a speculative STT POST in the background; if
        it finishes before silence_end_ms ticks over, return its text
        alongside the audio so the caller can skip the post-VAD STT.

        Returns (audio, speculated_text). speculated_text is None when
        we did not run speculation or it didn't beat the VAD clock.
        """
        # Seed the slice buffer with pre-roll — the audio immediately
        # before wake fired, which usually contains the start of the
        # user's question when they speak continuously through "hey
        # jarvis". The existing chunk loop will pull 30 ms VAD chunks
        # out of this and into `recorded`.
        preroll_frames = list(self._preroll)
        self._preroll.clear()
        if preroll_frames:
            slice_buf = np.concatenate(preroll_frames)
        else:
            slice_buf = np.zeros(0, dtype=np.int16)
        recorded: list[np.ndarray] = []
        speech_ms = 0
        silence_ms = 0
        elapsed_ms = 0
        had_speech = False
        max_ms = int(self._max_utterance_s * 1000)

        # Speculation state. A pending speculation is only valid for the
        # final audio if no new speech has arrived since it was submitted.
        speculation: Optional[Future] = None

        while elapsed_ms < max_ms:
            try:
                frame = self._audio_q.get(timeout=1.0)
            except queue.Empty:
                break
            slice_buf = np.concatenate([slice_buf, frame])
            while len(slice_buf) >= VAD_CHUNK:
                chunk = slice_buf[:VAD_CHUNK]
                slice_buf = slice_buf[VAD_CHUNK:]
                recorded.append(chunk)
                elapsed_ms += 30
                is_speech = self._vad.is_speech(chunk.tobytes(), SR)
                if is_speech:
                    speech_ms += 30
                    silence_ms = 0
                    if speech_ms >= self._min_speech_ms:
                        had_speech = True
                    # Speech resumed — any in-flight speculation is stale.
                    speculation = None
                elif had_speech:
                    silence_ms += 30
                    # First frame of trailing silence: kick off speculative STT.
                    if (
                        self._speculative_stt
                        and speculation is None
                        and silence_ms == 30
                    ):
                        audio_so_far = np.concatenate(recorded)
                        speculation = self._spec_executor.submit(
                            self._stt_via_http, audio_so_far
                        )
                    if silence_ms >= self._silence_end_ms:
                        audio = np.concatenate(recorded)
                        text = self._collect_speculation(speculation)
                        return audio, text
        if had_speech and recorded:
            audio = np.concatenate(recorded)
            text = self._collect_speculation(speculation)
            return audio, text
        return None, None

    @staticmethod
    def _collect_speculation(fut: Optional[Future]) -> Optional[str]:
        if fut is None:
            return None
        try:
            # Brief wait — if the speculation hasn't finished by the time
            # VAD declares end-of-utterance, fall back to the post-VAD STT
            # path so we don't stall the loop on a slow server.
            return fut.result(timeout=1.5)
        except Exception:
            return None

    def _stt_via_http(self, audio: np.ndarray) -> str:
        """Direct POST to whisper-server. Returns transcript or ''."""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            wf.writeframes(audio.tobytes())
        buf.seek(0)
        try:
            resp = self._http.post(
                self._whisper_url,
                files={"file": ("utt.wav", buf, "audio/wav")},
                data={
                    "temperature": "0",
                    "language": "en",
                    "response_format": "json",
                    # initial_prompt biases the decoder so it doesn't drop
                    # the first word on short clips. Every utterance here
                    # comes right after "hey jarvis", so seed with that.
                    "prompt": "Hey Jarvis,",
                },
                timeout=self._stt_timeout,
            )
            resp.raise_for_status()
            text = resp.json().get("text", "").strip()
        except Exception as e:
            self.get_logger().warn(f"speculative STT failed: {e}")
            return ""
        # Treat whisper's silence marker as no text
        if text.strip("()[]").upper().startswith("BLANK"):
            return ""
        return text

    def _write_wav(self, audio: np.ndarray) -> str:
        ts = int(time.time() * 1000)
        path = os.path.join(self._captures_dir, f"utt-{ts}.wav")
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            wf.writeframes(audio.tobytes())
        self.get_logger().info(f"captured {len(audio) / SR:.1f}s -> {path}")
        return path

    def _do_stt(self, wav_path: str) -> Optional[str]:
        self._stt_text = None
        self._stt_event.clear()
        msg = String()
        msg.data = json.dumps({"audio_path": wav_path})
        self._stt_pub.publish(msg)
        if not self._stt_event.wait(self._stt_timeout):
            self.get_logger().warn("stt timed out")
            return None
        return self._stt_text

    def _do_llm(self, prompt: str, system_prompt: Optional[str] = None) -> Optional[str]:
        self._llm_text = None
        self._llm_event.clear()
        msg = String()
        msg.data = json.dumps(
            {"prompt": prompt, "system": system_prompt or self._system_prompt}
        )
        self._llm_pub.publish(msg)
        if not self._llm_event.wait(self._llm_timeout):
            self.get_logger().warn("llm timed out")
            return None
        return self._llm_text

    def _iter_gemini_tokens(self, prompt: str, system_prompt: str):
        """Stream tokens from Gemini Flash via google-genai. Each yielded
        string is a partial reply chunk (usually multi-character)."""
        err = self._ensure_vision_client()
        if err:
            raise RuntimeError(err)
        from google.genai import types  # local import keeps cold path light

        stream = self._vision_client.models.generate_content_stream(
            model=self._chat_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
            ),
        )
        for chunk in stream:
            text = getattr(chunk, "text", None) or ""
            if text:
                yield text

    def _iter_ollama_tokens(self, prompt: str, system_prompt: str):
        """Stream tokens from a local Ollama. keep_alive=0 so the model
        unloads immediately after the response — Ollama is fallback-only,
        we never want it sitting on GPU/RAM between turns."""
        body = {
            "model": self._ollama_model,
            "prompt": prompt,
            "system": system_prompt,
            "stream": True,
            "keep_alive": 0,
        }
        r = self._http.post(
            self._ollama_url, json=body, stream=True, timeout=self._llm_timeout
        )
        r.raise_for_status()
        for raw in r.iter_lines(decode_unicode=True):
            if not raw:
                continue
            try:
                chunk = json.loads(raw)
            except json.JSONDecodeError:
                continue
            token = chunk.get("response", "")
            if token:
                yield token
            if chunk.get("done"):
                break

    # --- memory --------------------------------------------------------

    def _retrieve_memory(self, query: str) -> Optional[dict]:
        """Synchronously fetch facts + top-k relevant episodes for `query`.

        Bounded by `memory_retrieve_timeout_s` — if the memory service is
        slow or absent we return None and let the caller proceed with the
        bare system prompt rather than stalling the turn.
        """
        req_id = uuid.uuid4().hex
        pending = _PendingRetrieve()
        with self._memory_lock:
            self._memory_pending[req_id] = pending
        msg = String()
        msg.data = json.dumps(
            {"id": req_id, "query": query, "k": self._memory_k}
        )
        self._memory_retrieve_pub.publish(msg)
        if not pending.event.wait(self._memory_timeout):
            with self._memory_lock:
                self._memory_pending.pop(req_id, None)
            self.get_logger().warn(
                f"memory retrieve timed out after {self._memory_timeout:.2f}s"
            )
            return None
        with self._memory_lock:
            self._memory_pending.pop(req_id, None)
        return pending.payload

    def _store_turn(
        self,
        user_text: str,
        reply_text: str,
        route: str,
        audio_path: Optional[str] = None,
    ) -> None:
        """Fire-and-forget: tell memory_service_node to embed and persist
        this turn. Optionally includes a face JPG and audio path for the
        identity layer. Runs after speak-done so the user doesn't pay for
        the embedding work."""
        payload: dict = {
            "user_text": user_text,
            "reply_text": reply_text,
            "route": route,
        }
        if audio_path:
            payload["audio_path"] = audio_path
        # Snapshot the most recent face crop captured by the tracker.
        # Cleared on each turn so we don't tag the next utterance with a
        # face from minutes ago.
        face = self._latest_face_jpg
        self._latest_face_jpg = None
        if face is not None:
            payload["face_jpeg_b64"] = base64.b64encode(face).decode("ascii")
        msg = String()
        msg.data = json.dumps(payload)
        self._memory_store_pub.publish(msg)

    def _build_system_prompt(self, mem: Optional[dict]) -> str:
        """Assemble the system prompt for this turn: base persona, current
        local time, all canonical facts, and the top retrieved past turns.

        Time gets injected unconditionally because the LLM has no clock.
        Facts and episodes are optional — if memory is disabled or the
        retrieve timed out we still get the base prompt + time.
        """
        parts: list[str] = [self._system_prompt]

        now = datetime.datetime.now().astimezone()
        # strftime("%-I") strips the leading zero on hour. Linux-specific
        # but this whole project is Jetson Linux so that's fine.
        parts.append(
            "Current local time: "
            + now.strftime("%A, %B %-d %Y, %-I:%M %p %Z").strip()
            + "."
        )

        if mem:
            facts = mem.get("facts") or []
            if facts:
                lines = [f"- {f['value']}" for f in facts[:20]]
                parts.append("Things you've remembered:\n" + "\n".join(lines))

            episodes = mem.get("episodes") or []
            if episodes:
                now_t = time.time()
                lines = []
                for ep in episodes[:3]:
                    u = (ep.get("user_text") or "").strip()
                    r = (ep.get("reply_text") or "").strip()
                    if not u:
                        continue
                    age = _humanise_age(ep.get("created_at") or now_t, now_t)
                    who = ep.get("speaker_name") or "they"
                    if r:
                        lines.append(f'- {age}: {who} said "{u}", you replied "{r}"')
                    else:
                        lines.append(f'- {age}: {who} said "{u}"')
                if lines:
                    parts.append(
                        "Past related turns (for continuity, do not "
                        "repeat verbatim):\n" + "\n".join(lines)
                    )

        return "\n\n".join(parts)

    def _is_vision_request(self, text: str) -> bool:
        if not self._enable_vision:
            return False
        low = text.lower()
        return any(t in low for t in _VISION_TRIGGERS)

    def _ensure_vision_client(self) -> Optional[str]:
        """Lazy-init Gemini client. Returns an error message or None."""
        if self._vision_client is not None:
            return None
        if not os.environ.get("GEMINI_API_KEY"):
            return "GEMINI_API_KEY is not set"
        try:
            from google import genai

            self._vision_client = genai.Client()
            return None
        except Exception as e:
            return f"Gemini client init failed: {e}"

    def _snapshot(self) -> Optional[bytes]:
        """Return a JPEG of the current camera frame.

        Prefers the face-tracker's most recent BGR frame (the tracker
        already owns /dev/video0 during a turn). Falls back to opening
        the camera ourselves if the tracker isn't running. Returns None
        on failure; caller speaks an apology in that case.
        """
        # Tracker has a fresh frame already?
        with self._latest_frame_lock:
            cached = None if self._latest_frame is None else self._latest_frame.copy()
        if cached is not None:
            ok, encoded = cv2.imencode(
                ".jpg", cached, [int(cv2.IMWRITE_JPEG_QUALITY), self._vision_jpeg_q]
            )
            return encoded.tobytes() if ok else None

        with self._vision_camera_lock:
            cap = cv2.VideoCapture(self._vision_device, cv2.CAP_V4L2)
            if not cap.isOpened():
                self.get_logger().warn(
                    f"snapshot: could not open {self._vision_device}"
                )
                return None
            try:
                cap.set(
                    cv2.CAP_PROP_FOURCC,
                    cv2.VideoWriter_fourcc(*"MJPG"),
                )
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._vision_w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._vision_h)
                frame = None
                for _ in range(max(1, self._vision_warmup) + 1):
                    ok, frame = cap.read()
                    if not ok:
                        frame = None
                        break
                if frame is None:
                    self.get_logger().warn("snapshot: no frame from camera")
                    return None
                if self._vision_rotate:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                ok, encoded = cv2.imencode(
                    ".jpg",
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), self._vision_jpeg_q],
                )
                if not ok:
                    self.get_logger().warn("snapshot: jpeg encode failed")
                    return None
                return encoded.tobytes()
            finally:
                cap.release()

    def _handle_vision_turn(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> tuple[str, Optional[float]]:
        """Vision route: snapshot from /dev/video0 + prompt → Gemini → TTS.

        Prefers the cached /image_rotated/compressed frame if a continuous
        camera node happens to be running, otherwise grabs a fresh frame
        via cv2. `system_prompt` carries the augmented memory + time
        context; if None, falls back to the bare persona prompt.
        """
        sysp = system_prompt or self._system_prompt
        with self._frame_lock:
            jpeg = self._latest_jpeg
            mime = self._latest_format
        if jpeg is None:
            jpeg = self._snapshot()
            mime = "jpeg"

        # Reset streaming-TTS state so the drain math at the end works.
        with self._stream_lock:
            self._stream_expected = 0
            self._stream_received = 0
            self._stream_total_audio_ms = 0
            self._stream_first_resp_at = None
            self._stream_all_done.clear()

        def _say(text: str) -> tuple[str, Optional[float]]:
            """Helper: dispatch a single chunk and wait for drain."""
            first_dispatch = time.monotonic()
            self._dispatch_tts(text)
            if not self._stream_all_done.wait(timeout=self._tts_timeout):
                self.get_logger().warn("vision tts response timed out")
            with self._stream_lock:
                first_resp_at = self._stream_first_resp_at
                total_audio_ms = self._stream_total_audio_ms
            if first_resp_at is not None:
                drain_until = first_resp_at + total_audio_ms / 1000.0 + 0.4
                remaining = drain_until - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
            return text, first_dispatch

        if jpeg is None:
            return _say("I can't see anything yet — the camera isn't ready.")

        err = self._ensure_vision_client()
        if err:
            return _say(f"My eyes aren't online: {err}.")

        try:
            from google.genai import types

            t0 = time.monotonic()
            resp = self._vision_client.models.generate_content(
                model=self._vision_model,
                contents=[
                    types.Part.from_bytes(
                        data=jpeg, mime_type=f"image/{mime}"
                    ),
                    (
                        f"{sysp}\n\n"
                        "You are looking through your camera. Answer the "
                        "question in one or two short sentences. No emojis.\n"
                        f"Question: {prompt}"
                    ),
                ],
            )
            wall_ms = int((time.monotonic() - t0) * 1000)
        except Exception as e:
            return _say(f"Vision call failed: {e}")

        text = (getattr(resp, "text", None) or "").strip()
        if not text:
            return _say("I couldn't make sense of what I see.")
        self.get_logger().info(
            f"gemini vision: {wall_ms} ms ({len(jpeg)} byte {mime})"
        )
        return _say(text)

    def _stream_llm_to_tts(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> tuple[str, Optional[float]]:
        """Stream tokens from Ollama, dispatch each completed sentence to
        TTS as soon as it arrives, then wait for the player to drain.

        Returns (full_reply_text, monotonic_time_of_first_tts_dispatch).
        first_tts_dispatch is what you want for "perceived latency" since
        the player starts producing audio shortly after that.
        `system_prompt` carries the augmented memory + time context;
        if None, falls back to the bare persona prompt.
        """
        # Reset streaming state for this turn.
        with self._stream_lock:
            self._stream_expected = 0
            self._stream_received = 0
            self._stream_total_audio_ms = 0
            self._stream_first_resp_at = None
            self._stream_all_done.clear()

        sysp = system_prompt or self._system_prompt

        # Pick backend order. Default: Gemini primary, Ollama fallback.
        # On any failure mid-stream we abandon the partial reply rather
        # than splicing two backends — the user would hear a tone change.
        order: list[str]
        if self._llm_primary == "ollama":
            order = ["ollama", "gemini"]
        else:
            order = ["gemini", "ollama"]

        tokens_iter = None
        backend = ""
        last_err = None
        for candidate in order:
            try:
                if candidate == "gemini":
                    tokens_iter = self._iter_gemini_tokens(prompt, sysp)
                else:
                    tokens_iter = self._iter_ollama_tokens(prompt, sysp)
                backend = candidate
                break
            except Exception as e:
                last_err = e
                self.get_logger().warn(f"{candidate} stream init failed: {e}")
                continue
        if tokens_iter is None:
            self.get_logger().error(f"all LLM backends failed; last: {last_err}")
            return "", None
        self.get_logger().info(f"llm backend: {backend}")

        full: list[str] = []
        sentence_buf = ""
        first_dispatch_at: Optional[float] = None

        def maybe_flush_sentence(buf: str) -> tuple[str, str]:
            """Return (sentence_to_send, remainder) if a boundary was hit,
            else ('', buf)."""
            # Find the earliest sentence-end punctuation followed by space
            # or newline. Skip cases where preceded by a digit (e.g. "1. ").
            for i in range(len(buf) - 1):
                c = buf[i]
                nxt = buf[i + 1]
                if c in ".!?" and nxt in (" ", "\n"):
                    if i > 0 and buf[i - 1].isdigit():
                        continue
                    head = buf[: i + 1].strip()
                    tail = buf[i + 2 :].lstrip()
                    if head:
                        return head, tail
                    return "", tail
            return "", buf

        try:
            for token in tokens_iter:
                if not token:
                    continue
                full.append(token)
                sentence_buf += token
                # Drain as many completed sentences as we can.
                while True:
                    sent, sentence_buf = maybe_flush_sentence(sentence_buf)
                    if not sent:
                        break
                    if first_dispatch_at is None:
                        first_dispatch_at = time.monotonic()
                    self._dispatch_tts(sent)
        except Exception as e:
            self.get_logger().warn(f"{backend} stream broke mid-reply: {e}")

        # Send any trailing buffer that didn't end in punctuation.
        trailing = sentence_buf.strip()
        if trailing:
            if first_dispatch_at is None:
                first_dispatch_at = time.monotonic()
            self._dispatch_tts(trailing)

        if first_dispatch_at is None:
            return "", None

        # Wait for every TTS response to land, then for the player to
        # finish draining.
        if not self._stream_all_done.wait(timeout=self._tts_timeout):
            self.get_logger().warn(
                f"tts responses incomplete "
                f"({self._stream_received}/{self._stream_expected}); proceeding"
            )

        with self._stream_lock:
            first_resp_at = self._stream_first_resp_at
            total_audio_ms = self._stream_total_audio_ms

        if first_resp_at is not None:
            # Player starts playback shortly after the first response lands.
            # All chunks play back-to-back via the persistent ALSA stream.
            drain_until = first_resp_at + total_audio_ms / 1000.0 + 0.4
            remaining = drain_until - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)

        return "".join(full).strip(), first_dispatch_at

    def _dispatch_tts(self, text: str) -> None:
        """Send one sentence to /tts/request and count it."""
        with self._stream_lock:
            self._stream_expected += 1
        msg = String()
        msg.data = json.dumps({"text": text})
        self._tts_pub.publish(msg)

    def _do_tts(self, text: str) -> Optional[float]:
        """Returns monotonic time when synth finished (or None if timeout)."""
        self._tts_ms = 0
        self._tts_event.clear()
        msg = String()
        msg.data = json.dumps({"text": text})
        self._tts_pub.publish(msg)
        if not self._tts_event.wait(self._tts_timeout):
            self.get_logger().warn("tts timed out")
            return None
        synth_done_at = time.monotonic()
        # tts_service_node publishes when synthesis finishes; the player
        # picks up the file ~immediately. Sleep the audio duration plus a
        # small margin so we don't wake on our own voice.
        if self._tts_ms:
            time.sleep(self._tts_ms / 1000.0 + 0.4)
        return synth_done_at

    def destroy_node(self) -> bool:
        self._stop.set()
        self._stop_face_tracking()
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass
        return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = VoiceNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
