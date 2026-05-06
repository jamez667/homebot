"""Drivetrain node: Hiwonder I2C motor driver, /cmd_vel in, /odom + TF out.

Diff-drive kinematics. Skid on tracks accepted; IMU fusion will correct later.
"""
from __future__ import annotations

import math
from typing import Optional

import rclpy
from geometry_msgs.msg import Quaternion, TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import TransformBroadcaster

from drivetrain.hiwonder import (
    DEFAULT_I2C_ADDRESS,
    MOTOR_TYPE_JGB37,
    HiwonderMotorDriver,
)


def yaw_to_quat(yaw: float) -> Quaternion:
    q = Quaternion()
    q.z = math.sin(yaw * 0.5)
    q.w = math.cos(yaw * 0.5)
    return q


class DrivetrainNode(Node):
    def __init__(self) -> None:
        super().__init__("drivetrain_node")

        # --- Parameters ---
        self.declare_parameter("i2c_bus", 7)
        self.declare_parameter("i2c_address", DEFAULT_I2C_ADDRESS)
        self.declare_parameter("motor_type", MOTOR_TYPE_JGB37)
        self.declare_parameter("wheel_radius_m", 0.025)
        self.declare_parameter("wheel_separation_m", 0.105)
        self.declare_parameter("encoder_cpr", 1320)  # measure on hardware: 1320 or 3960
        self.declare_parameter("max_linear_velocity", 0.5)
        self.declare_parameter("max_angular_velocity", 3.0)
        self.declare_parameter("cmd_vel_timeout_s", 0.5)
        self.declare_parameter("odom_rate_hz", 50.0)
        self.declare_parameter("publish_tf", True)
        self.declare_parameter("odom_frame_id", "odom")
        self.declare_parameter("base_frame_id", "base_link")
        self.declare_parameter("left_channel", 0)
        self.declare_parameter("right_channel", 1)
        self.declare_parameter("invert_left", False)
        self.declare_parameter("invert_right", False)

        gp = self.get_parameter
        self.i2c_bus: int = gp("i2c_bus").value
        self.i2c_address: int = gp("i2c_address").value
        self.motor_type: int = gp("motor_type").value
        self.r: float = float(gp("wheel_radius_m").value)
        self.sep: float = float(gp("wheel_separation_m").value)
        self.cpr: int = int(gp("encoder_cpr").value)
        self.v_max: float = float(gp("max_linear_velocity").value)
        self.w_max: float = float(gp("max_angular_velocity").value)
        self.cmd_timeout: float = float(gp("cmd_vel_timeout_s").value)
        self.odom_rate: float = float(gp("odom_rate_hz").value)
        self.publish_tf: bool = bool(gp("publish_tf").value)
        self.odom_frame: str = gp("odom_frame_id").value
        self.base_frame: str = gp("base_frame_id").value
        self.ch_left: int = int(gp("left_channel").value)
        self.ch_right: int = int(gp("right_channel").value)
        self.inv_left: int = -1 if gp("invert_left").value else 1
        self.inv_right: int = -1 if gp("invert_right").value else 1

        # --- Hardware ---
        self.driver = HiwonderMotorDriver(self.i2c_bus, self.i2c_address)
        self.driver.set_motor_type(self.motor_type)
        self.driver.set_encoder_polarity([0, 0, 0, 0])
        self.driver.stop_all()

        # --- Odom state ---
        self.x: float = 0.0
        self.y: float = 0.0
        self.yaw: float = 0.0
        self._prev_left: Optional[int] = None
        self._prev_right: Optional[int] = None
        self._prev_time: Optional[Time] = None

        # --- cmd_vel watchdog ---
        self._last_cmd_time: Time = self.get_clock().now()
        self._last_cmd: tuple[float, float] = (0.0, 0.0)

        # --- Pub/Sub ---
        self.odom_pub = self.create_publisher(Odometry, "odom", 50)
        self.tf_bcast = TransformBroadcaster(self) if self.publish_tf else None
        self.create_subscription(Twist, "cmd_vel", self._on_cmd_vel, 10)

        # --- Timers ---
        self.create_timer(1.0 / self.odom_rate, self._tick)

        self.get_logger().info(
            f"drivetrain_node started — bus={self.i2c_bus} addr=0x{self.i2c_address:02X} "
            f"r={self.r}m sep={self.sep}m cpr={self.cpr}"
        )

    # --- Kinematics ---

    def _wheel_speeds_to_pulses(self, v_left: float, v_right: float) -> tuple[int, int]:
        """m/s -> encoder pulses/sec."""
        rev_per_sec_l = v_left / (2.0 * math.pi * self.r)
        rev_per_sec_r = v_right / (2.0 * math.pi * self.r)
        return int(round(rev_per_sec_l * self.cpr)), int(round(rev_per_sec_r * self.cpr))

    def _pulses_to_distance(self, dticks: int) -> float:
        """encoder ticks -> linear distance (m) for one wheel."""
        if self.cpr == 0:
            return 0.0
        return (dticks / self.cpr) * (2.0 * math.pi * self.r)

    # --- cmd_vel ---

    def _on_cmd_vel(self, msg: Twist) -> None:
        v = max(-self.v_max, min(self.v_max, msg.linear.x))
        w = max(-self.w_max, min(self.w_max, msg.angular.z))
        self._last_cmd = (v, w)
        self._last_cmd_time = self.get_clock().now()

    def _apply_cmd(self, v: float, w: float) -> None:
        v_left = v - w * self.sep * 0.5
        v_right = v + w * self.sep * 0.5
        p_left, p_right = self._wheel_speeds_to_pulses(v_left, v_right)
        speeds = [0, 0, 0, 0]
        speeds[self.ch_left] = self.inv_left * p_left
        speeds[self.ch_right] = self.inv_right * p_right
        try:
            self.driver.set_speeds(speeds)
        except OSError as e:
            self.get_logger().warn(f"I2C write_speeds failed: {e}", throttle_duration_sec=1.0)

    # --- Odom tick ---

    def _tick(self) -> None:
        now = self.get_clock().now()

        # cmd_vel watchdog
        age = (now - self._last_cmd_time).nanoseconds * 1e-9
        if age > self.cmd_timeout:
            self._apply_cmd(0.0, 0.0)
        else:
            v, w = self._last_cmd
            self._apply_cmd(v, w)

        # encoders
        try:
            counts = self.driver.read_encoders()
        except OSError as e:
            self.get_logger().warn(f"I2C read_encoders failed: {e}", throttle_duration_sec=1.0)
            return

        left_raw = counts[self.ch_left] * self.inv_left
        right_raw = counts[self.ch_right] * self.inv_right

        if self._prev_left is None or self._prev_time is None:
            self._prev_left = left_raw
            self._prev_right = right_raw
            self._prev_time = now
            return

        d_left = self._pulses_to_distance(left_raw - self._prev_left)
        d_right = self._pulses_to_distance(right_raw - (self._prev_right or 0))
        dt = (now - self._prev_time).nanoseconds * 1e-9
        self._prev_left = left_raw
        self._prev_right = right_raw
        self._prev_time = now
        if dt <= 0.0:
            return

        d_center = 0.5 * (d_left + d_right)
        d_yaw = (d_right - d_left) / self.sep

        # midpoint integration on yaw
        self.yaw += d_yaw
        self.x += d_center * math.cos(self.yaw - 0.5 * d_yaw)
        self.y += d_center * math.sin(self.yaw - 0.5 * d_yaw)

        vx = d_center / dt
        wz = d_yaw / dt
        self._publish_odom(now, vx, wz)

    def _publish_odom(self, stamp: Time, vx: float, wz: float) -> None:
        ros_stamp = stamp.to_msg()
        q = yaw_to_quat(self.yaw)

        odom = Odometry()
        odom.header.stamp = ros_stamp
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation = q
        odom.twist.twist.linear.x = vx
        odom.twist.twist.angular.z = wz
        self.odom_pub.publish(odom)

        if self.tf_bcast is not None:
            t = TransformStamped()
            t.header.stamp = ros_stamp
            t.header.frame_id = self.odom_frame
            t.child_frame_id = self.base_frame
            t.transform.translation.x = self.x
            t.transform.translation.y = self.y
            t.transform.rotation = q
            self.tf_bcast.sendTransform(t)

    def shutdown(self) -> None:
        try:
            self.driver.close()
        except Exception as e:
            self.get_logger().warn(f"driver close failed: {e}")


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = DrivetrainNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
