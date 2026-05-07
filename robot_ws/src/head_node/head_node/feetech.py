"""Minimal Feetech / SCS serial-bus driver for STS3215 servos.

Talks to the bus through a USB-to-half-duplex adapter (e.g. Waveshare
Bus Servo Adapter). The adapter handles direction switching internally —
we just write packet bytes and read responses.

This implements the subset we need: ping, write goal position, read
present position, write arbitrary register. The full SDK (sync_write,
reg_write, action, etc.) is intentionally left out of v0.

Wire format (Dynamixel V1 / SCS):
    [0xFF 0xFF id length instruction <params...> checksum]
    length    = len(params) + 2
    checksum  = (~(id + length + instruction + sum(params))) & 0xFF
"""

from __future__ import annotations

import time

import serial

INST_PING = 0x01
INST_READ_DATA = 0x02
INST_WRITE_DATA = 0x03

REG_ID = 0x05
REG_BAUD = 0x06
REG_GOAL_POSITION = 0x2A  # 2 bytes (LSB, MSB) + goal_time(2) + goal_speed(2)
REG_PRESENT_POSITION = 0x38  # 2 bytes

_HEADER = b"\xff\xff"


def _checksum(payload: bytes) -> int:
    return (~sum(payload)) & 0xFF


class Bus:
    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        baud: int = 1_000_000,
        timeout_s: float = 0.1,
    ) -> None:
        self._ser = serial.Serial(port, baudrate=baud, timeout=timeout_s)

    def close(self) -> None:
        try:
            self._ser.close()
        except Exception:
            pass

    # --- raw transactions ----------------------------------------------

    def _send(self, servo_id: int, instruction: int, params: bytes = b"") -> None:
        payload = bytes([servo_id, len(params) + 2, instruction]) + bytes(params)
        packet = _HEADER + payload + bytes([_checksum(payload)])
        self._ser.reset_input_buffer()
        self._ser.write(packet)
        self._ser.flush()

    def _read_status(self) -> dict | None:
        """Read one SCS status packet from the bus, or None on timeout."""
        # Resync to header. If the previous read got out of phase we
        # consume bytes until we see two consecutive 0xFFs.
        last = 0
        deadline = time.monotonic() + self._ser.timeout
        while time.monotonic() < deadline:
            b = self._ser.read(1)
            if not b:
                return None
            if b == b"\xff" and last == 0xFF:
                break
            last = b[0]
        else:
            return None
        head = self._ser.read(2)  # id, length
        if len(head) != 2:
            return None
        servo_id, length = head[0], head[1]
        body = self._ser.read(length)
        if len(body) != length:
            return None
        error = body[0]
        params = bytes(body[1:-1])
        return {"id": servo_id, "error": error, "params": params}

    # --- public ops ----------------------------------------------------

    def ping(self, servo_id: int) -> dict | None:
        self._send(servo_id, INST_PING)
        return self._read_status()

    def write_register(self, servo_id: int, address: int, data: bytes) -> None:
        self._send(
            servo_id, INST_WRITE_DATA, bytes([address]) + bytes(data)
        )

    def write_goal_position(
        self, servo_id: int, position: int, speed: int = 1500
    ) -> None:
        position = max(0, min(4095, int(position)))
        speed = max(0, min(2400, int(speed)))
        # 6 bytes starting at REG_GOAL_POSITION:
        # position(L,H), goal_time(L,H), goal_speed(L,H)
        data = bytes(
            [
                position & 0xFF,
                (position >> 8) & 0xFF,
                0,
                0,
                speed & 0xFF,
                (speed >> 8) & 0xFF,
            ]
        )
        self.write_register(servo_id, REG_GOAL_POSITION, data)

    def read_present_position(self, servo_id: int) -> int | None:
        self._send(
            servo_id, INST_READ_DATA, bytes([REG_PRESENT_POSITION, 2])
        )
        resp = self._read_status()
        if resp is None or resp["id"] != servo_id or len(resp["params"]) < 2:
            return None
        return resp["params"][0] | (resp["params"][1] << 8)
