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
                        # 640x480 @ 10 fps. We were at 1280x720 @ 15 fps but
                        # the camera's isochronous bandwidth request was big
                        # enough to push the Jetson USB 2.0 root over the
                        # limit and crash the xHCI controller — see
                        # 'usb 1-2.3: Not enough bandwidth for altsetting 0'
                        # in the kernel log. 640x480 @ 10 cuts the request
                        # by ~4x. Moving to a USB 3.0 port is the proper
                        # fix; this is the cheap software safety net.
                        "image_width": 640,
                        "image_height": 480,
                        "framerate": 10.0,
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
