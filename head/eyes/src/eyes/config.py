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

# Per-panel hardware rotation, applied via the GC9A01 MADCTL register so the
# rotation is free (no per-frame transform). Must be one of 0, 90, 180, 270.
# Screens are mounted sideways on opposite sides of the head, so left and
# right need opposite rotations to keep the rendered image upright. If the
# eyes end up upside-down, swap these two values.
LEFT_DISPLAY_ROTATION_DEG: int = 90
RIGHT_DISPLAY_ROTATION_DEG: int = 270

# Eye commands arrive over a USB-gadget CDC-ACM serial device exposed by
# the Pi to the Jetson — same physical cable that powers the Pi. No wifi
# or routing involved; if the cable is plugged in, the link is up. The
# device name is fixed by the g_serial driver; rare to override.
SERIAL_DEVICE: str = "/dev/ttyGS0"

TARGET_FPS: int = 30

# Per-eye tilt servos (DSPower DS-S007M micro hobby servos, 1-2 ms PWM @ 50 Hz).
# Pin 32 = GPIO 12 = hardware PWM0, pin 33 = GPIO 13 = hardware PWM1 — using
# the hardware channels so the eye-renderer's pygame loop can't jitter the
# servo timing. Range is downward-only: 0 deg = level, +25 deg = full droop
# (Wall-E-style emotion). Adjust EYE_TILT_*_PULSE_S to match your linkage.
EYE_LEFT_TILT_PIN: int = 12
EYE_RIGHT_TILT_PIN: int = 13
EYE_TILT_MAX_DEG: float = 25.0  # full droop
EYE_TILT_MIN_DEG: float = 0.0   # neutral

# Software slew limit applied in EyeTiltServos.update(). The DS-S007M
# slams at ~300 deg/s if you let it; capping at 30 deg/s makes the
# motion read as a deliberate gesture instead of a twitch. Raise for
# snappier reactions, lower for sleepier ones.
EYE_TILT_MAX_RATE_DEG_PER_S: float = 30.0

# Pulse widths driving the servos. Per-eye because (a) the two servos are
# mounted opposite-handed, so the right eye's droop direction is the
# inverted pulse direction, and (b) the mechanical zero of each linkage
# isn't exactly at 1.5 ms — measured by trimming until each eye sits level.
# tilt=0 -> NEUTRAL, tilt=MAX -> FULL_DROOP, linear interpolation between.
EYE_LEFT_TILT_NEUTRAL_PULSE_S: float = 0.00158
EYE_LEFT_TILT_FULL_DROOP_PULSE_S: float = 0.00133  # left droops by decreasing pulse
EYE_RIGHT_TILT_NEUTRAL_PULSE_S: float = 0.00150
EYE_RIGHT_TILT_FULL_DROOP_PULSE_S: float = 0.00175  # right droops by increasing pulse
