"""Bring up Slamtec RPLIDAR C1 via the official rplidar_ros driver.

Usage:
    ros2 launch perception rplidar_c1.launch.py
    ros2 launch perception rplidar_c1.launch.py serial_port:=/dev/ttyUSB0
"""
from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory("perception")
    default_params = os.path.join(pkg_share, "config", "rplidar_c1.yaml")

    serial_port = LaunchConfiguration("serial_port")
    frame_id = LaunchConfiguration("frame_id")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "serial_port",
                default_value="/dev/rplidar",
                description="Serial device. Default expects udev symlink /dev/rplidar.",
            ),
            DeclareLaunchArgument(
                "frame_id",
                default_value="laser",
                description="TF frame for /scan.",
            ),
            Node(
                package="rplidar_ros",
                executable="rplidar_node",
                name="rplidar_node",
                output="screen",
                parameters=[
                    default_params,
                    {"serial_port": serial_port, "frame_id": frame_id},
                ],
            ),
        ]
    )
