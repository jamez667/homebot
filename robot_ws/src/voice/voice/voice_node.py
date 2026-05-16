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

import datetime
import io
import json
import os
import queue
import socket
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
    "You are Homebot, a small home robot. Reply briefly and casually, "
    "at most two short sentences. No emojis."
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

        # Eye feedback (homeeyes.local Pi, UDP newline-JSON on :5005). We
        # fire commands at every voice_node state change so the user sees
        # visual ack of "I heard you" the instant the wake word lands.
        self.declare_parameter(
            "homeeyes_host",
            os.environ.get("HOMEEYES_HOST", "homeeyes.local"),
        )
        self.declare_parameter(
            "homeeyes_port",
            int(os.environ.get("HOMEEYES_PORT", "5005")),
        )
        self._eye_host: str = gp("homeeyes_host").value
        self._eye_port: int = int(gp("homeeyes_port").value)
        self._eye_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="eye"
        )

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
        self.create_subscription(String, "/stt/response", self._on_stt, 10)
        self.create_subscription(String, "/llm/response", self._on_llm, 10)
        self.create_subscription(String, "/tts/response", self._on_tts, 10)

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

    def _eyes(self, state: Optional[str] = None, color: Optional[str] = None) -> None:
        """Fire-and-forget homeeyes commands. Async so a slow mDNS lookup
        doesn't stall a state transition. Either argument may be None."""
        if state:
            self._send_eye({"cmd": "state", "value": state})
        if color:
            self._send_eye({"cmd": "color", "hex": color})

    def _send_eye(self, cmd: dict) -> None:
        self._eye_executor.submit(self._do_send_eye, cmd)

    def _do_send_eye(self, cmd: dict) -> None:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.settimeout(0.5)
                s.sendto(
                    (json.dumps(cmd) + "\n").encode("utf-8"),
                    (self._eye_host, self._eye_port),
                )
        except OSError as e:
            self.get_logger().warn(f"eye {cmd} failed: {e}")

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
            if score >= self._wake_threshold:
                self.get_logger().info(f"wake! score={score:.2f}")
                self._handle_wake()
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

    def _handle_wake(self) -> None:
        t_wake = time.monotonic()
        # Visual ack the instant we hear the wake word — cyan + listening
        # animation. This is the single biggest "responsiveness" win.
        self._eyes("listening", "#00aaff")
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
        # Purple while looking, green while just talking.
        self._eyes("speaking", "#aa44ff" if route == "vision" else "#22cc44")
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
            self._store_turn(text, reply, route)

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
        self._set_state(STATE_IDLE)
        self._eyes("idle", "#888888")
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

    def _store_turn(self, user_text: str, reply_text: str, route: str) -> None:
        """Fire-and-forget: tell memory_service_node to embed and persist
        this turn. Runs after speak-done so the user doesn't pay for it."""
        msg = String()
        msg.data = json.dumps(
            {
                "user_text": user_text,
                "reply_text": reply_text,
                "route": route,
            }
        )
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
                    if r:
                        lines.append(f'- {age}: they said "{u}", you replied "{r}"')
                    else:
                        lines.append(f'- {age}: they said "{u}"')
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
        """Open /dev/video0 with cv2 V4L2, grab one frame, return JPEG bytes.

        Held under a lock because cv2.VideoCapture can't share /dev/video0
        with itself (and we don't want overlapping turns to fight). Returns
        None if anything went wrong; caller speaks an apology in that case.
        """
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
