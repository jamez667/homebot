"""Bring up Slamtec RPLIDAR C1 via sllidar_ros2.

We use Slamtec's official sllidar_ros2 driver (cloned into
robot_ws/src/sllidar_ros2 — see external.repos at the workspace root)
because the apt-shipped ros-humble-rplidar-ros bundles SDK 2.0.0,
which doesn't fully support the C1's protocol. This wrapper is a thin
layer that forwards our preferred defaults (udev symlink at
/dev/rplidar, frame_id 'laser') into sllidar_ros2's own launch file.

    ros2 launch perception rplidar_c1.launch.py
    ros2 launch perception rplidar_c1.launch.py serial_port:=/dev/ttyUSB0
"""

from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description() -> LaunchDescription:
    sllidar_share = get_package_share_directory("sllidar_ros2")
    sllidar_launch = os.path.join(
        sllidar_share, "launch", "sllidar_c1_launch.py"
    )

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
            DeclareLaunchArgument(
                "scan_mode",
                default_value="Standard",
                description="C1 supports: Standard.",
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(sllidar_launch),
                launch_arguments={
                    "serial_port": LaunchConfiguration("serial_port"),
                    "frame_id": LaunchConfiguration("frame_id"),
                    "scan_mode": LaunchConfiguration("scan_mode"),
                }.items(),
            ),
        ]
    )
