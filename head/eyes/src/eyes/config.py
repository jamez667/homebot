"""Pin assignments and runtime config. BCM numbering throughout."""

from __future__ import annotations

# SPI bus + chip-select routing. spidev0.0 = CE0 (GPIO 8) = left eye;
# spidev0.1 = CE1 (GPIO 7) = right eye. Hardware CS is asserted by the
# SPI peripheral during transfers, so we don't toggle CS in software.
SPI_BUS: int = 0
SPI_DEV_LEFT: int = 0
SPI_DEV_RIGHT: int = 1

# Conservative starting clock; GC9A01 datasheet allows up to ~80 MHz.
# Bump to 62_500_000 once stable end-to-end.
SPI_HZ: int = 40_000_000

# Shared command/data and reset lines.
DC_PIN: int = 25
RST_PIN: int = 27

DISPLAY_WIDTH: int = 240
DISPLAY_HEIGHT: int = 240

UDP_HOST: str = "0.0.0.0"
UDP_PORT: int = 5005

TARGET_FPS: int = 30

# Per-eye tilt servos (DSPower DS-S007M micro hobby servos, 1-2 ms PWM @ 50 Hz).
# Pin 12 = GPIO 18 = hardware PWM0, pin 35 = GPIO 19 = hardware PWM1 — using
# the hardware channels so the eye-renderer's pygame loop can't jitter the
# servo timing. Range is downward-only: 0 deg = level, +25 deg = full droop
# (Wall-E-style emotion). Adjust EYE_TILT_*_PULSE_S to match your linkage.
EYE_LEFT_TILT_PIN: int = 18
EYE_RIGHT_TILT_PIN: int = 19
EYE_TILT_MAX_DEG: float = 25.0  # full droop
EYE_TILT_MIN_DEG: float = 0.0   # neutral

# Pulse widths driving the servo. 1.5 ms is the typical neutral. We map
# 0..25 deg onto a 0..max-droop slice of the pulse range. Sign of the
# delta depends on which way the servo horn faces; flip if needed.
EYE_TILT_NEUTRAL_PULSE_S: float = 0.0015
EYE_TILT_FULL_DROOP_PULSE_S: float = 0.00125  # 1.25 ms = 25 deg down on our mount
