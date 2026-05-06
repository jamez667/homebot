"""Bring up slam_toolbox (async online mapping) + static base_link->laser TF.

Requires /scan and odom->base_link TF already publishing (from rplidar +
drivetrain). Run those separately or use mapping.launch.py for the full
stack.

LIDAR mounting offset (laser_x/y/z, laser_yaw) defaults to zero — measure
the physical mount position on the DPC-XGL2 chassis and override via launch
args.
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
    slam_params = os.path.join(pkg_share, "config", "slam_toolbox.yaml")

    laser_x = LaunchConfiguration("laser_x")
    laser_y = LaunchConfiguration("laser_y")
    laser_z = LaunchConfiguration("laser_z")
    laser_yaw = LaunchConfiguration("laser_yaw")

    return LaunchDescription(
        [
            DeclareLaunchArgument("laser_x", default_value="0.0"),
            DeclareLaunchArgument("laser_y", default_value="0.0"),
            DeclareLaunchArgument("laser_z", default_value="0.0"),
            DeclareLaunchArgument("laser_yaw", default_value="0.0"),
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="base_to_laser_tf",
                arguments=[
                    "--x", laser_x,
                    "--y", laser_y,
                    "--z", laser_z,
                    "--roll", "0",
                    "--pitch", "0",
                    "--yaw", laser_yaw,
                    "--frame-id", "base_link",
                    "--child-frame-id", "laser",
                ],
            ),
            Node(
                package="slam_toolbox",
                executable="async_slam_toolbox_node",
                name="slam_toolbox",
                output="screen",
                parameters=[slam_params],
            ),
        ]
    )
