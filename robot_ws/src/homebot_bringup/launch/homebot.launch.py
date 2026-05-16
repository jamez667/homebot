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
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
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
            _bool_arg("lidar", "true", "Run sllidar_ros2 (RPLIDAR C1)"),
            _bool_arg("camera", "true", "Run usb_cam (InnoMaker UVC)"),
            _bool_arg("voice", "true", "Run llm + tts + stt + audio_output_node"),
            _bool_arg("voice_loop", "true", "Run voice_node (wake-word -> STT -> LLM -> TTS)"),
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
                parameters=[{"default_voice": "bm_george"}],
                condition=IfCondition(LaunchConfiguration("voice")),
            ),
            # whisper.cpp CUDA STT backend. stt_service_node is a thin client
            # that POSTs WAVs here so the model stays resident in VRAM.
            ExecuteProcess(
                cmd=[
                    os.path.expanduser("~/whisper.cpp/build/bin/whisper-server"),
                    "-m", os.path.expanduser("~/whisper.cpp/models/ggml-base.en.bin"),
                    "--host", "127.0.0.1",
                    "--port", "8786",
                    "-l", "en",
                    "-t", "4",
                    "-bs", "1",
                ],
                name="whisper_server",
                output="screen",
                condition=IfCondition(LaunchConfiguration("voice")),
            ),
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
            # Head pan/tilt (Waveshare bus servo)
            Node(
                package="head_node",
                executable="servo_node",
                name="head_servo_node",
                output="screen",
                parameters=[{"port": "/dev/homebot_head_bus"}],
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
