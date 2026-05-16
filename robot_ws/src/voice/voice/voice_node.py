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

import io
import json
import os
import queue
import threading
import time
import wave
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Optional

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
        # Speculative STT: as soon as VAD sees the first 30 ms of trailing
        # silence, fire a background POST to whisper-server on the audio
        # captured so far. By the time silence reaches silence_end_ms the
        # transcript is usually back, so we skip the post-VAD STT wait.
        self.declare_parameter(
            "whisper_url", "http://127.0.0.1:8786/inference"
        )
        self.declare_parameter("speculative_stt", True)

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

        # Streaming LLM → TTS settings. We talk to Ollama directly so we can
        # dispatch each sentence to TTS as soon as the LLM produces it,
        # rather than waiting for the full reply.
        self.declare_parameter(
            "ollama_url", "http://127.0.0.1:11434/api/generate"
        )
        self.declare_parameter("ollama_model", "qwen2.5:3b")
        self.declare_parameter("stream_llm", True)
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
        # we send the latest camera frame to Gemini Vision instead of the
        # text LLM. Gemini client init is lazy so the node still runs when
        # GEMINI_API_KEY isn't set (vision turns just speak an apology).
        self.declare_parameter("enable_vision", True)
        self.declare_parameter("vision_model", "gemini-2.5-flash")
        self._enable_vision: bool = bool(gp("enable_vision").value)
        self._vision_model: str = gp("vision_model").value
        self._vision_client = None
        self._frame_lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_format: str = "jpeg"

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

        self._stt_text: Optional[str] = None
        self._stt_event = threading.Event()
        self._llm_text: Optional[str] = None
        self._llm_event = threading.Event()
        self._tts_ms: int = 0
        self._tts_event = threading.Event()

        mic_index = self._find_input_device(self._mic_substring)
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

        self.get_logger().info("voice_node ready: say 'hey jarvis'")

    # --- audio + ROS callbacks ---

    @staticmethod
    def _find_input_device(substring: str) -> Optional[int]:
        for i, dev in enumerate(sd.query_devices()):
            if substring.lower() in dev["name"].lower() and dev["max_input_channels"] > 0:
                return i
        return None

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

        self._set_state(STATE_SPEAK)
        t_llm_start = time.monotonic()
        route = "vision" if self._is_vision_request(text) else "llm"
        if route == "vision":
            reply, first_tts_at = self._handle_vision_turn(text)
        elif self._stream_llm:
            reply, first_tts_at = self._stream_llm_to_tts(text)
        else:
            reply = self._do_llm(text) or ""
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
        self._drain_queue()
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

    def _do_llm(self, prompt: str) -> Optional[str]:
        self._llm_text = None
        self._llm_event.clear()
        msg = String()
        msg.data = json.dumps(
            {"prompt": prompt, "system": self._system_prompt}
        )
        self._llm_pub.publish(msg)
        if not self._llm_event.wait(self._llm_timeout):
            self.get_logger().warn("llm timed out")
            return None
        return self._llm_text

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

    def _handle_vision_turn(
        self, prompt: str
    ) -> tuple[str, Optional[float]]:
        """Vision route: latest camera frame + prompt → Gemini → TTS."""
        with self._frame_lock:
            jpeg = self._latest_jpeg
            mime = self._latest_format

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

    def _stream_llm_to_tts(self, prompt: str) -> tuple[str, Optional[float]]:
        """Stream tokens from Ollama, dispatch each completed sentence to
        TTS as soon as it arrives, then wait for the player to drain.

        Returns (full_reply_text, monotonic_time_of_first_tts_dispatch).
        first_tts_dispatch is what you want for "perceived latency" since
        the player starts producing audio shortly after that.
        """
        # Reset streaming state for this turn.
        with self._stream_lock:
            self._stream_expected = 0
            self._stream_received = 0
            self._stream_total_audio_ms = 0
            self._stream_first_resp_at = None
            self._stream_all_done.clear()

        body = {
            "model": self._ollama_model,
            "prompt": prompt,
            "system": self._system_prompt,
            "stream": True,
        }
        try:
            r = self._http.post(
                self._ollama_url, json=body, stream=True, timeout=self._llm_timeout
            )
            r.raise_for_status()
        except requests.RequestException as e:
            self.get_logger().warn(f"ollama stream failed: {e}")
            return "", None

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
            for raw in r.iter_lines(decode_unicode=True):
                if not raw:
                    continue
                try:
                    chunk = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                token = chunk.get("response", "")
                if token:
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
                if chunk.get("done"):
                    break
        except requests.RequestException as e:
            self.get_logger().warn(f"ollama stream broke: {e}")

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
