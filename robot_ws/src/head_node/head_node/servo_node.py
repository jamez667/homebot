"""ROS node driving the head's pan + tilt STS3215 servos.

Servos hang off a USB-to-half-duplex bus adapter (Waveshare Bus Servo
Adapter or similar). This node owns that serial port and translates
JSON commands on /head/request to SCS bus packets, publishing replies
on /head/response.

Wire protocol (matches what was the Pico-bridge protocol — unchanged
upstream so MCP tools and chat router don't have to care):

  request:  {"cmd":"ping", "id":<n>?}
            {"cmd":"pan_tilt", "pan":<deg>, "tilt":<deg>, "speed":<0-2400>?}
            {"cmd":"raw", "id":<n>, "position":<0-4095>, "speed":<0-2400>?}
            {"cmd":"set_id", "from":<old>, "to":<new>}
  response: {"ok": true, ...} or {"ok": false, "error": "..."}

Soft limits (matched on MCP side too): pan +/-90 deg, tilt +/-60 deg.
"""

from __future__ import annotations

import json
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from .feetech import REG_ID, Bus

PAN_LIMIT_DEG = 90.0
TILT_LIMIT_DEG = 60.0
RANGE_DEG = 300.0  # full mechanical range mapped to 0..4095 ticks


def angle_to_position(angle_deg: float, range_deg: float = RANGE_DEG) -> int:
    return int(2048 + (angle_deg / range_deg) * 4096.0)


class HeadServoNode(Node):
    def __init__(self) -> None:
        super().__init__("head_servo_node")

        # Waveshare adapter is typically a CH340-based USB serial; shows up
        # at /dev/ttyUSB0. Override per setup.
        self.declare_parameter("port", "/dev/ttyUSB0")
        self.declare_parameter("baud", 1_000_000)
        self.declare_parameter("pan_id", 1)
        self.declare_parameter("tilt_id", 2)

        port: str = self.get_parameter("port").value
        baud: int = int(self.get_parameter("baud").value)
        self._pan_id: int = int(self.get_parameter("pan_id").value)
        self._tilt_id: int = int(self.get_parameter("tilt_id").value)

        try:
            self._bus = Bus(port=port, baud=baud)
        except Exception as e:
            self.get_logger().error(f"failed to open {port} @ {baud}: {e}")
            raise

        self._lock = threading.Lock()

        self._pub = self.create_publisher(String, "/head/response", 10)
        self._sub = self.create_subscription(
            String, "/head/request", self._on_request, 10
        )

        self.get_logger().info(
            f"head_servo_node ready: port={port} baud={baud} "
            f"pan_id={self._pan_id} tilt_id={self._tilt_id}"
        )

    def _on_request(self, msg: String) -> None:
        try:
            req = json.loads(msg.data)
        except json.JSONDecodeError as e:
            self._reply({"ok": False, "error": f"invalid JSON: {e}"})
            return
        if not isinstance(req, dict) or "cmd" not in req:
            self._reply({"ok": False, "error": "expected object with 'cmd'"})
            return

        cmd = req.get("cmd")
        try:
            if cmd == "ping":
                pid = int(req.get("id", self._pan_id))
                with self._lock:
                    resp = self._bus.ping(pid)
                self._reply(
                    {
                        "ok": resp is not None,
                        "id": pid,
                        "responded": resp is not None,
                        "error": None if resp else "no reply",
                    }
                )
            elif cmd == "pan_tilt":
                pan = max(
                    -PAN_LIMIT_DEG,
                    min(PAN_LIMIT_DEG, float(req.get("pan", 0.0))),
                )
                tilt = max(
                    -TILT_LIMIT_DEG,
                    min(TILT_LIMIT_DEG, float(req.get("tilt", 0.0))),
                )
                speed = int(req.get("speed", 1500))
                with self._lock:
                    self._bus.write_goal_position(
                        self._pan_id, angle_to_position(pan), speed
                    )
                    self._bus.write_goal_position(
                        self._tilt_id, angle_to_position(tilt), speed
                    )
                self._reply(
                    {"ok": True, "pan": pan, "tilt": tilt, "speed": speed}
                )
            elif cmd == "raw":
                sid = int(req["id"])
                pos = int(req["position"])
                speed = int(req.get("speed", 1500))
                with self._lock:
                    self._bus.write_goal_position(sid, pos, speed)
                self._reply(
                    {"ok": True, "id": sid, "position": pos, "speed": speed}
                )
            elif cmd == "set_id":
                old_id = int(req["from"])
                new_id = int(req["to"])
                with self._lock:
                    self._bus.write_register(old_id, REG_ID, [new_id])
                self._reply(
                    {
                        "ok": True,
                        "from": old_id,
                        "to": new_id,
                        "note": "power-cycle the servo if its ID didn't take",
                    }
                )
            else:
                self._reply({"ok": False, "error": f"unknown cmd: {cmd!r}"})
        except Exception as e:
            self._reply({"ok": False, "error": f"handler exception: {e!r}"})

    def _reply(self, payload: dict) -> None:
        msg = String()
        msg.data = json.dumps(payload)
        self._pub.publish(msg)

    def destroy_node(self) -> bool:
        self._bus.close()
        return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = HeadServoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
