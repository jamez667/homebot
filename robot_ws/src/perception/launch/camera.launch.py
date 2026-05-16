"""USB camera bring-up.

Runs ros-humble-usb-cam against /dev/video0 (the InnoMaker 1080p UVC
webcam). MJPEG path so the camera does the JPEG encoding on-chip and
the host only pays the JPEG decode cost for downstream consumers.
Resolution and rate set conservatively — VLM downscales anyway.

The camera is physically mounted upside-down on the head, so a small
sidecar (perception/image_rotate_node) decodes each JPEG, rotates 180°,
and republishes on /image_rotated/compressed. Downstream vision
consumers (voice_node, MCP look_around) subscribe to the rotated topic.
"""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            Node(
                package="usb_cam",
                executable="usb_cam_node_exe",
                name="head_camera",
                output="screen",
                parameters=[
                    {
                        "video_device": "/dev/video0",
                        "pixel_format": "mjpeg2rgb",
                        "image_width": 1280,
                        "image_height": 720,
                        "framerate": 15.0,
                        "camera_name": "head_camera",
                        "camera_frame_id": "head_camera_link",
                        "auto_exposure": 3,  # auto
                    }
                ],
                remappings=[
                    ("image_raw", "/image_raw"),
                    ("image_raw/compressed", "/image_raw/compressed"),
                    ("camera_info", "/camera_info"),
                ],
            ),
            Node(
                package="perception",
                executable="image_rotate_node",
                name="image_rotate_node",
                output="screen",
                parameters=[{"rotation_deg": 180}],
            ),
        ]
    )
