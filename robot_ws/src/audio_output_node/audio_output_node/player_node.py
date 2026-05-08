"""Plays /tts/response WAVs through the I2S speaker via `aplay`.

Subscribes to /tts/response (std_msgs/String JSON, as published by
voice/tts_service_node). For each successful reply, looks at the
`audio_path` field and runs `aplay -D <device> <path>` in a worker
thread so back-to-back utterances queue rather than overlap.

Defaults assume MAX98357A I2S audio on the Jetson Orin Nano (see
memory/jetson_i2s_audio_setup.md): card 1 = APE, device 0 = ADMAIF1,
routed by amixer to I2S2. `plughw:1,0` so any sample rate is
auto-resampled to the I2S2 hardware clock (48 kHz).
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class PlayerNode(Node):
    def __init__(self) -> None:
        super().__init__("audio_player_node")

        self.declare_parameter("alsa_device", "plughw:1,0")
        self.declare_parameter("aplay_binary", "aplay")
        self._device: str = self.get_parameter("alsa_device").value
        self._aplay: str = self.get_parameter("aplay_binary").value

        self._queue: queue.Queue[str] = queue.Queue()
        self._stop = threading.Event()
        self._worker = threading.Thread(
            target=self._play_loop, name="audio-player", daemon=True
        )
        self._worker.start()

        self.create_subscription(String, "/tts/response", self._on_tts, 10)

        self.get_logger().info(
            f"audio_player_node ready: device={self._device}"
        )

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
        self.get_logger().debug(f"queued: {path}")

    def _play_loop(self) -> None:
        while not self._stop.is_set():
            try:
                path = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            self.get_logger().info(f"playing: {os.path.basename(path)}")
            try:
                # Quiet: no progress bar / banner. Block until done so the
                # next queued utterance plays sequentially.
                subprocess.run(
                    [self._aplay, "-q", "-D", self._device, path],
                    check=False,
                    timeout=120,
                )
            except FileNotFoundError:
                self.get_logger().error(
                    f"`{self._aplay}` not on PATH; install alsa-utils"
                )
            except subprocess.TimeoutExpired:
                self.get_logger().warn("aplay timed out")
            except Exception as e:
                self.get_logger().warn(f"aplay error: {e}")

    def destroy_node(self) -> bool:
        self._stop.set()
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
