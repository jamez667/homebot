"""Serial bridge between ROS topics and the body's Pi Pico.

Owns /dev/ttyACM0 exclusively. Subscribes to /body/request (std_msgs/String,
JSON-encoded) and forwards each line to the Pico over USB CDC. A reader
thread tails the Pico's stdout and republishes each line on /body/response.

Wire protocol matches the Pico firmware (body/pico/main.py):
    request:  {"cmd":"ping"} | {"cmd":"grab","angle":N} | {"cmd":"calibrate_current"}
    reply:    {"ok": true, ...} | {"ok": false, "error": "..."}
    event:    {"event":"bumper", "id":N, "state":"pressed"|"released"}
              {"event":"current", "amps":N}    streamed at ~10 Hz

Thin passthrough. Higher-level consumers (MCP tools, behavior node)
parse JSON to pull out the relevant fields. Replies and asynchronous
events share the same /body/response topic.
"""

from __future__ import annotations

import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

try:
    import serial  # pyserial
except ImportError as e:  # pragma: no cover
    raise SystemExit("pyserial not installed; sudo apt install python3-serial") from e


class SerialBridgeNode(Node):
    def __init__(self) -> None:
        super().__init__("body_serial_bridge")

        self.declare_parameter("port", "/dev/ttyACM0")
        # USB CDC ignores baud, but pyserial requires a value.
        self.declare_parameter("baud", 115200)

        port: str = self.get_parameter("port").value
        baud: int = int(self.get_parameter("baud").value)

        try:
            self._ser = serial.Serial(port, baudrate=baud, timeout=0.1)
        except serial.SerialException as e:
            self.get_logger().error(f"failed to open {port}: {e}")
            raise

        self._write_lock = threading.Lock()
        self._stop = threading.Event()

        self._pub = self.create_publisher(String, "/body/response", 10)
        self._sub = self.create_subscription(
            String, "/body/request", self._on_request, 10
        )

        self._reader = threading.Thread(
            target=self._read_loop, name="body-serial-reader", daemon=True
        )
        self._reader.start()

        self.get_logger().info(f"body_serial_bridge ready on {port}")

    def _on_request(self, msg: String) -> None:
        line = msg.data.strip()
        if not line:
            return
        with self._write_lock:
            try:
                self._ser.write((line + "\n").encode("utf-8"))
            except serial.SerialException as e:
                self.get_logger().warn(f"serial write failed: {e}")

    def _read_loop(self) -> None:
        buf = bytearray()
        while not self._stop.is_set():
            try:
                chunk = self._ser.read(256)
            except serial.SerialException as e:
                self.get_logger().warn(f"serial read failed: {e}")
                continue
            if not chunk:
                continue
            buf.extend(chunk)
            while b"\n" in buf:
                line, _, rest = buf.partition(b"\n")
                buf = bytearray(rest)
                text = line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                msg = String()
                msg.data = text
                self._pub.publish(msg)
                self.get_logger().debug(f"<- {text}")

    def destroy_node(self) -> bool:
        self._stop.set()
        try:
            self._ser.close()
        except Exception:
            pass
        return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = SerialBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
