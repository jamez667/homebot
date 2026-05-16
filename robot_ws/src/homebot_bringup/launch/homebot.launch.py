"""Top-level homebot bring-up.

Brings up everything currently wired and tested live. Hardware-blocked
nodes (head pan/tilt servos, body Pico bumpers/grabber) are commented
out — uncomment when you wire them.

    ros2 launch homebot_bringup homebot.launch.py

Boolean toggle args (default on/off shown):
    lidar:=true        sllidar_ros2 → /scan
    camera:=true       usb_cam → /image_raw + /image_raw/compressed
    voice:=true        llm + tts + stt + audio_output_node
    voice_loop:=true   voice_node (wake-word "hey jarvis" → STT → LLM → TTS)
    mcp:=true          MCP server on 0.0.0.0:8765
    head:=false        head_node servo_node (Waveshare bus servo bridge)
    body:=false        body_node serial_bridge_node (Pico)

Examples:
    ros2 launch homebot_bringup homebot.launch.py lidar:=false
    ros2 launch homebot_bringup homebot.launch.py head:=true body:=true
"""

from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _bool_arg(name: str, default: str = "true", description: str = "") -> DeclareLaunchArgument:
    return DeclareLaunchArgument(name, default_value=default, description=description)


def generate_launch_description() -> LaunchDescription:
    perception_share = get_package_share_directory("perception")
    rplidar_launch = os.path.join(
        perception_share, "launch", "rplidar_c1.launch.py"
    )
    camera_launch = os.path.join(
        perception_share, "launch", "camera.launch.py"
    )

    return LaunchDescription(
        [
            # lidar default is OFF until we actually need /scan (SLAM / Nav2).
            # The C1 chews USB bandwidth that competes with the ReSpeaker on
            # the same bus and isn't doing anything useful for the voice
            # loop. Re-enable with `lidar:=true` when you start mapping.
            _bool_arg("lidar", "false", "Run sllidar_ros2 (RPLIDAR C1)"),
            # camera default is OFF: the camera's UVC altsetting allocation
            # trips a JetPack-6 xHCI bug when it's the second isochronous
            # device on the bus (alongside the ReSpeaker). voice_node opens
            # /dev/video0 directly via cv2 on demand for vision turns, so
            # we don't need usb_cam running 24/7. Re-enable with
            # `camera:=true` if you want the continuous /image_raw stream
            # (e.g. SLAM, MCP look_around).
            _bool_arg("camera", "false", "Run usb_cam (InnoMaker UVC)"),
            _bool_arg("voice", "true", "Run llm + tts + stt + audio_output_node"),
            _bool_arg("voice_loop", "true", "Run voice_node (wake-word -> STT -> LLM -> TTS)"),
            _bool_arg("memory", "true", "Run memory_service_node (SQLite + sqlite-vec)"),
            _bool_arg("mcp", "true", "Run MCP server on 0.0.0.0:8765"),
            _bool_arg("head", "false", "Run head_node servo_node (Waveshare adapter)"),
            _bool_arg("body", "false", "Run body_node serial_bridge_node (Pico)"),
            # Perception
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(rplidar_launch),
                condition=IfCondition(LaunchConfiguration("lidar")),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(camera_launch),
                condition=IfCondition(LaunchConfiguration("camera")),
            ),
            # Voice stack
            Node(
                package="voice",
                executable="llm_service_node",
                name="llm_service_node",
                output="screen",
                condition=IfCondition(LaunchConfiguration("voice")),
            ),
            Node(
                package="voice",
                executable="tts_service_node",
                name="tts_service_node",
                output="screen",
                # Force kokoro-onnx onto the Jetson CUDA EP. The lib reads
                # this env var (see kokoro_onnx/__init__.py:46) and defaults
                # to CPUExecutionProvider otherwise.
                additional_env={"ONNX_PROVIDER": "CUDAExecutionProvider"},
                parameters=[{"default_voice": "bf_isabella"}],
                condition=IfCondition(LaunchConfiguration("voice")),
            ),
            # stt_service_node now runs Parakeet TDT 0.6B v2 in-process via
            # onnx-asr on CUDA — no separate whisper-server.
            Node(
                package="voice",
                executable="stt_service_node",
                name="stt_service_node",
                output="screen",
                condition=IfCondition(LaunchConfiguration("voice")),
            ),
            Node(
                package="audio_output_node",
                executable="player_node",
                name="audio_player_node",
                output="screen",
                condition=IfCondition(LaunchConfiguration("voice")),
            ),
            # Memory: SQLite facts + sqlite-vec episode embeddings. CPU
            # embedder by default so it doesn't fight Parakeet for VRAM.
            Node(
                package="memory",
                executable="memory_service_node",
                name="memory_service_node",
                output="screen",
                condition=IfCondition(LaunchConfiguration("memory")),
            ),
            # Voice loop (wake-word -> STT -> LLM -> TTS orchestrator)
            Node(
                package="voice",
                executable="voice_node",
                name="voice_node",
                output="screen",
                condition=IfCondition(LaunchConfiguration("voice_loop")),
            ),
            # MCP server
            Node(
                package="mcp_server",
                executable="mcp_server",
                name="mcp_server",
                output="screen",
                condition=IfCondition(LaunchConfiguration("mcp")),
            ),
            # Head pan/tilt (Waveshare bus servo).
            # Pan capped at ±10° because the eye-display ribbon cables
            # are short and would bind on a full-range pan. Tilt is
            # asymmetric: generous upward travel (so the camera can see
            # the user's face) but constrained downward.
            Node(
                package="head_node",
                executable="servo_node",
                name="head_servo_node",
                output="screen",
                parameters=[
                    {
                        "port": "/dev/homebot_head_bus",
                        # Physical wiring on this robot is opposite the
                        # head_servo_node defaults: ID 1 is tilt, ID 2 is pan.
                        "pan_id": 2,
                        "tilt_id": 1,
                        "pan_limit_deg": 10.0,
                        "tilt_min_deg": -10.0,
                        "tilt_max_deg": 25.0,
                    }
                ],
                condition=IfCondition(LaunchConfiguration("head")),
            ),
            # Body Pico (bumpers/current/grabber)
            Node(
                package="body_node",
                executable="serial_bridge_node",
                name="body_serial_bridge",
                output="screen",
                parameters=[{"port": "/dev/homebot_pico"}],
                condition=IfCondition(LaunchConfiguration("body")),
            ),
        ]
    )
