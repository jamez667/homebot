"""Plays /tts/response WAVs through the I2S speaker via a persistent
`aplay` stream.

Subscribes to /tts/response (std_msgs/String JSON, as published by
voice/tts_service_node). For each successful reply, looks at the
`audio_path` field, reads the WAV (24 kHz mono S16 from Kokoro), and
writes its raw samples into a single long-lived `aplay` subprocess
that runs continuously and fills idle gaps with silence.

Why one long-lived `aplay` instead of `aplay <file>` per utterance:
the MAX98357A's clock-detect circuit mutes the speaker when I2S BCLK
stops and unmutes when it resumes. Each open/close therefore produces
a startup/shutdown pop. Keeping a single stream open with a constant
flow of samples (silence between utterances, speech during them)
keeps BCLK alive and eliminates the per-utterance pop pair.

Defaults assume MAX98357A I2S audio on the Jetson Orin Nano (see
memory/jetson_i2s_audio_setup.md): card APE, device 0 = ADMAIF1,
routed by amixer to I2S2. `plughw:APE,0` is by card name so USB-audio
hotplug can't shuffle us onto HDMI.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
import wave

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

# Kokoro emits 24 kHz mono S16. plughw resamples to the I2S2 48 kHz
# hardware clock for us.
_SR = 24000
_CHANNELS = 1
_SAMPLE_WIDTH = 2  # bytes per sample
# 20 ms of silence at a time when idle: small enough that a new
# utterance starts within a frame, big enough that we don't spin.
_SILENCE_FRAMES = _SR // 50
_SILENCE_BYTES = b"\x00" * (_SILENCE_FRAMES * _CHANNELS * _SAMPLE_WIDTH)


class PlayerNode(Node):
    def __init__(self) -> None:
        super().__init__("audio_player_node")

        self.declare_parameter("alsa_device", "plughw:APE,0")
        self.declare_parameter("aplay_binary", "aplay")
        self._device: str = self.get_parameter("alsa_device").value
        self._aplay: str = self.get_parameter("aplay_binary").value

        # At boot the I2S device can be momentarily busy (PulseAudio
        # probing it, or the kernel module not yet ready). aplay exits
        # immediately in that case; without a retry the play loop hits
        # BrokenPipe on its first silence write and the node sits dead
        # for the rest of its life. Retry until aplay stays alive past
        # a short settle window, or give up after timeout_s.
        self._proc = self._spawn_aplay(timeout_s=30.0)

        self._queue: queue.Queue[str] = queue.Queue()
        self._stop = threading.Event()
        self._worker = threading.Thread(
            target=self._play_loop, name="audio-player", daemon=True
        )
        self._worker.start()

        self.create_subscription(String, "/tts/response", self._on_tts, 10)

        self.get_logger().info(
            f"audio_player_node ready: device={self._device} "
            f"(persistent stream, {_SR} Hz mono)"
        )

    def _spawn_aplay(self, timeout_s: float) -> subprocess.Popen:
        argv = [
            self._aplay,
            "-D", self._device,
            "-t", "raw",
            "-f", "S16_LE",
            "-r", str(_SR),
            "-c", str(_CHANNELS),
        ]
        deadline = time.monotonic() + timeout_s
        attempt = 0
        while True:
            attempt += 1
            proc = subprocess.Popen(
                argv, stdin=subprocess.PIPE, stderr=subprocess.PIPE
            )
            if proc.stdin is None:
                raise RuntimeError("aplay did not expose stdin pipe")
            # aplay opens the ALSA device synchronously, so if the device
            # is busy it dies within a few hundred ms. Sleep a tick then
            # check whether it's still running.
            time.sleep(0.3)
            if proc.poll() is None:
                if attempt > 1:
                    self.get_logger().info(
                        f"aplay live on attempt {attempt} ({self._device})"
                    )
                return proc
            stderr = b""
            try:
                stderr = proc.stderr.read() if proc.stderr else b""
            except Exception:
                pass
            msg = stderr.decode("utf-8", "replace").strip() or f"exit={proc.returncode}"
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"aplay failed to start on {self._device} after "
                    f"{attempt} attempts: {msg}"
                )
            self.get_logger().warn(
                f"aplay attempt {attempt} died ({msg}); retrying"
            )
            time.sleep(0.5)

    def _on_tts(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        if not isinstance(payload, dict) or not payload.get("ok"):
            return
        path = payload.get("audio_path")
        if not isinstance(path, str) or not os.path.isfile(path):
            self.get_logger().warn(f"tts response missing/invalid audio_path: {path!r}")
            return
        self._queue.put(path)

    def _play_loop(self) -> None:
        assert self._proc.stdin is not None
        while not self._stop.is_set():
            try:
                path = self._queue.get_nowait()
            except queue.Empty:
                # Idle: keep BCLK alive with a frame of silence. Pipe write
                # blocks once aplay's buffer fills, so this naturally
                # tracks playback rate.
                try:
                    self._proc.stdin.write(_SILENCE_BYTES)
                    self._proc.stdin.flush()
                except BrokenPipeError:
                    self.get_logger().error("aplay pipe broken; exiting play loop")
                    return
                continue

            self.get_logger().info(f"playing: {os.path.basename(path)}")
            try:
                self._stream_wav(path)
            except Exception as e:
                self.get_logger().warn(f"play failed for {path}: {e}")

    def _stream_wav(self, path: str) -> None:
        """Read a 24 kHz mono S16 WAV and write its frames into the stream."""
        assert self._proc.stdin is not None
        with wave.open(path, "rb") as wf:
            if wf.getframerate() != _SR or wf.getnchannels() != _CHANNELS or wf.getsampwidth() != _SAMPLE_WIDTH:
                self.get_logger().warn(
                    f"unexpected WAV format ({wf.getnchannels()}ch "
                    f"{wf.getsampwidth() * 8}-bit @{wf.getframerate()}Hz); "
                    f"resampling not implemented, skipping {path}"
                )
                return
            while not self._stop.is_set():
                frames = wf.readframes(_SILENCE_FRAMES)
                if not frames:
                    return
                self._proc.stdin.write(frames)
                self._proc.stdin.flush()

    def destroy_node(self) -> bool:
        self._stop.set()
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        except Exception:
            pass
        return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = PlayerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
