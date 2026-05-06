"""Hiwonder Encoder Motor Driver Module v1.4 — I2C wrapper.

Protocol matches the board's published Arduino / Raspberry Pi sample code.
Register addresses below are taken from those samples; VERIFY against the
vendor documentation when the board arrives before driving real motors.

Motor channels are 0-based (0..3). Speed is a signed pulses/sec value;
sign sets direction. Encoder counts are cumulative signed int32 per channel.
"""
from __future__ import annotations

import struct
import threading
from typing import Sequence

from smbus2 import SMBus

# Register map — VERIFY with vendor doc on hardware arrival.
ADC_BAT_ADDR: int = 0x00
MOTOR_TYPE_ADDR: int = 0x14
MOTOR_ENCODER_POLARITY_ADDR: int = 0x15
MOTOR_FIXED_PWM_ADDR: int = 0x1F           # 4 bytes signed -100..100
MOTOR_FIXED_SPEED_ADDR: int = 0x33         # 4 × int16 little-endian, pulses/sec
MOTOR_ENCODER_TOTAL_ADDR: int = 0x3C       # 4 × int32 little-endian, cumulative

# Motor types accepted by the board.
MOTOR_TYPE_NONE: int = 0
MOTOR_TYPE_TT: int = 1
MOTOR_TYPE_N20: int = 2
MOTOR_TYPE_JGB37: int = 3

DEFAULT_I2C_ADDRESS: int = 0x34


class HiwonderMotorDriver:
    """Thin SMBus wrapper around the Hiwonder 4-channel encoder motor board."""

    def __init__(self, bus: int, address: int = DEFAULT_I2C_ADDRESS) -> None:
        self._bus_num = bus
        self._addr = address
        self._bus = SMBus(bus)
        self._lock = threading.Lock()

    def close(self) -> None:
        with self._lock:
            try:
                self._write_speeds_raw([0, 0, 0, 0])
            finally:
                self._bus.close()

    def set_motor_type(self, motor_type: int) -> None:
        with self._lock:
            self._bus.write_i2c_block_data(self._addr, MOTOR_TYPE_ADDR, [motor_type & 0xFF])

    def set_encoder_polarity(self, polarity: Sequence[int]) -> None:
        """polarity: 4 values, each 0 or 1. 1 inverts that channel's encoder sign."""
        if len(polarity) != 4:
            raise ValueError("polarity must have 4 entries")
        data = [int(bool(p)) for p in polarity]
        with self._lock:
            self._bus.write_i2c_block_data(self._addr, MOTOR_ENCODER_POLARITY_ADDR, data)

    def set_speeds(self, pulses_per_sec: Sequence[int]) -> None:
        """Write all 4 channel target speeds in pulses/sec (signed int16)."""
        if len(pulses_per_sec) != 4:
            raise ValueError("pulses_per_sec must have 4 entries")
        with self._lock:
            self._write_speeds_raw(pulses_per_sec)

    def _write_speeds_raw(self, pulses_per_sec: Sequence[int]) -> None:
        clamped = [max(-32768, min(32767, int(v))) for v in pulses_per_sec]
        payload = list(struct.pack("<4h", *clamped))
        self._bus.write_i2c_block_data(self._addr, MOTOR_FIXED_SPEED_ADDR, payload)

    def stop_all(self) -> None:
        self.set_speeds([0, 0, 0, 0])

    def read_encoders(self) -> tuple[int, int, int, int]:
        """Return cumulative signed encoder counts for all 4 channels."""
        with self._lock:
            raw = self._bus.read_i2c_block_data(self._addr, MOTOR_ENCODER_TOTAL_ADDR, 16)
        a, b, c, d = struct.unpack("<4i", bytes(raw))
        return a, b, c, d

    def read_battery_mv(self) -> int:
        """Battery voltage in millivolts, as reported by the board's onboard ADC."""
        with self._lock:
            raw = self._bus.read_i2c_block_data(self._addr, ADC_BAT_ADDR, 2)
        (mv,) = struct.unpack("<H", bytes(raw))
        return mv
