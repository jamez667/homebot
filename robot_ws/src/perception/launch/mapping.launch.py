"""Full manual-mapping bring-up: drivetrain + RPLIDAR + SLAM.

Drive the robot with teleop (e.g. teleop_twist_keyboard publishing /cmd_vel)
while this is running; slam_toolbox will incrementally build /map.

Save the map afterwards:
    ros2 run nav2_map_server map_saver_cli -f ~/maps/home
"""
from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    perception_share = get_package_share_directory("perception")

    rplidar = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(perception_share, "launch", "rplidar_c1.launch.py")
        )
    )
    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(perception_share, "launch", "slam.launch.py")
        )
    )
    drivetrain = Node(
        package="drivetrain",
        executable="drivetrain_node",
        name="drivetrain_node",
        output="screen",
    )

    return LaunchDescription([drivetrain, rplidar, slam])
