"""Per-eye tilt servos.

Two DSPower DS-S007M micro hobby servos (one per eye) driven by the
BCM2837 hardware PWM peripheral via /sys/class/pwm. GPIO 12 = PWM0,
GPIO 13 = PWM1. Range is downward-only: 0 deg = neutral,
EYE_TILT_MAX_DEG = full Wall-E droop. Updates are cheap, so the
renderer pushes the latest AppState tilt every frame.

Requires the pwm-2chan dtoverlay (added by scripts/install.sh) and
export+chmod of the channels (done by eyes.service's ExecStartPre).
On a host where neither is set up the class silently no-ops via
available=False, which is what we want for headless dev on the Jetson.

Power: feed the servos from a separate 5 V rail. Pi Zero's onboard 5 V
will brown out under stall (DS-S007M peak draw ~250 mA x 2 + Pi Zero =
risky).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from . import config


# pwm-2chan exposes channel 0 (GPIO 12) and channel 1 (GPIO 13) under
# pwmchip0. We pick the channel by index, not by GPIO number, since the
# pin->channel mapping is fixed by the dtoverlay parameters.
_PWMCHIP = Path("/sys/class/pwm/pwmchip0")
_PERIOD_NS = 20_000_000  # 50 Hz servo frame


def _pin_to_channel(pin: int) -> int:
    if pin == 12:
        return 0
    if pin == 13:
        return 1
    raise ValueError(f"Unsupported PWM pin {pin}; pwm-2chan only maps 12 and 13.")


class _SysfsPWMChannel:
    """A single hardware-PWM channel under /sys/class/pwm/pwmchip0."""

    def __init__(self, channel: int) -> None:
        self._dir = _PWMCHIP / f"pwm{channel}"
        if not self._dir.is_dir():
            raise FileNotFoundError(
                f"{self._dir} not present — was the channel exported?"
            )
        # Period first, then duty (kernel rejects duty > period).
        (self._dir / "period").write_text(f"{_PERIOD_NS}\n")
        (self._dir / "duty_cycle").write_text("0\n")
        (self._dir / "enable").write_text("0\n")

    def set_pulse_seconds(self, pulse_s: float) -> None:
        """Set the high-time of the 50 Hz frame. 0 disables output."""
        duty_ns = max(0, min(_PERIOD_NS, int(pulse_s * 1e9)))
        # Ensure enable matches whether we have a pulse.
        if duty_ns == 0:
            (self._dir / "enable").write_text("0\n")
            (self._dir / "duty_cycle").write_text("0\n")
            return
        (self._dir / "duty_cycle").write_text(f"{duty_ns}\n")
        (self._dir / "enable").write_text("1\n")

    def detach(self) -> None:
        try:
            (self._dir / "enable").write_text("0\n")
            (self._dir / "duty_cycle").write_text("0\n")
        except OSError:
            pass


def _step_toward(current: float, target: float, max_step: float) -> float:
    """Move `current` toward `target` by at most `max_step` (always positive)."""
    if max_step <= 0:
        return current
    delta = target - current
    if delta > max_step:
        return current + max_step
    if delta < -max_step:
        return current - max_step
    return target


def _deg_to_pulse_s(deg: float, neutral_s: float, full_droop_s: float) -> float:
    """Map 0..MAX tilt angle to a pulse width in seconds for one eye.

    Sign of (full_droop_s - neutral_s) encodes the servo's mounting handedness,
    so the same angle range produces opposite physical motion on the two eyes.
    """
    deg = max(config.EYE_TILT_MIN_DEG, min(config.EYE_TILT_MAX_DEG, deg))
    span = config.EYE_TILT_MAX_DEG - config.EYE_TILT_MIN_DEG
    if span == 0:
        return neutral_s
    fraction = (deg - config.EYE_TILT_MIN_DEG) / span
    return neutral_s + fraction * (full_droop_s - neutral_s)


class EyeTiltServos:
    """Two hardware-PWM servo channels, written each render frame.

    Maintains a software-slewed *current* angle that walks toward the
    *target* passed to update() at most config.EYE_TILT_MAX_RATE_DEG_PER_S.
    The renderer calls update() ~30x/s so the slew is smooth at any
    achievable rate. Without this cap the servo slams to position in
    ~150 ms, which reads as a twitch instead of a gesture.
    """

    def __init__(self) -> None:
        self._left: Optional[_SysfsPWMChannel] = None
        self._right: Optional[_SysfsPWMChannel] = None
        # On a non-Pi host, or before the dtoverlay is active, /sys/class/pwm
        # won't have what we need. Silently no-op so the renderer can still
        # run for development.
        try:
            self._left = _SysfsPWMChannel(_pin_to_channel(config.EYE_LEFT_TILT_PIN))
            self._right = _SysfsPWMChannel(_pin_to_channel(config.EYE_RIGHT_TILT_PIN))
        except (FileNotFoundError, PermissionError, OSError):
            self._left = None
            self._right = None

        # Slew state.
        self._cur_left: float = 0.0
        self._cur_right: float = 0.0
        self._last_t: Optional[float] = None

    @property
    def available(self) -> bool:
        return self._left is not None and self._right is not None

    def update(self, left_deg: float, right_deg: float) -> None:
        if not self.available:
            return
        now = time.monotonic()
        if self._last_t is None:
            # First call after init — snap to the requested target so we
            # don't slew up from a phantom (0, 0) on the very first frame.
            self._cur_left = left_deg
            self._cur_right = right_deg
        else:
            dt = now - self._last_t
            max_step = config.EYE_TILT_MAX_RATE_DEG_PER_S * max(0.0, dt)
            self._cur_left = _step_toward(self._cur_left, left_deg, max_step)
            self._cur_right = _step_toward(self._cur_right, right_deg, max_step)
        self._last_t = now

        self._left.set_pulse_seconds(_deg_to_pulse_s(
            self._cur_left,
            config.EYE_LEFT_TILT_NEUTRAL_PULSE_S,
            config.EYE_LEFT_TILT_FULL_DROOP_PULSE_S,
        ))
        self._right.set_pulse_seconds(_deg_to_pulse_s(
            self._cur_right,
            config.EYE_RIGHT_TILT_NEUTRAL_PULSE_S,
            config.EYE_RIGHT_TILT_FULL_DROOP_PULSE_S,
        ))

    def detach(self) -> None:
        for ch in (self._left, self._right):
            if ch is not None:
                ch.detach()
