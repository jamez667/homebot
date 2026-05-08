"""Per-eye tilt servos.

Two DSPower DS-S007M micro hobby servos (one per eye) wired to the Pi
Zero's hardware PWM channels (GPIO 18 = PWM0, GPIO 19 = PWM1). Range
is downward-only: 0 deg = neutral, EYE_TILT_MAX_DEG = full Wall-E
droop. Updates are cheap, so the renderer pushes the latest AppState
tilt to the servos every frame; servos hold position between frames.

Power: feed the servos from a separate 5 V rail. Pi Zero's onboard 5 V
will brown out under stall (DS-S007M peak draw ~250 mA × 2 + Pi Zero =
risky).
"""

from __future__ import annotations

from typing import Optional

try:
    from gpiozero import Servo

    _HAVE_GPIO = True
except Exception:  # pragma: no cover
    _HAVE_GPIO = False

from . import config


def _deg_to_value(deg: float, neutral_pulse_s: float, droop_pulse_s: float) -> float:
    """Map a 0..MAX tilt angle to a gpiozero.Servo value in [-1, 1].

    gpiozero.Servo uses min_pulse_width / max_pulse_width as the [-1, 1]
    endpoints. We pin those at our two pulse widths so value=-1 = neutral,
    value=+1 = full droop. (Or vice versa — caller can flip if the horn
    is mounted reversed.)
    """
    deg = max(config.EYE_TILT_MIN_DEG, min(config.EYE_TILT_MAX_DEG, deg))
    if config.EYE_TILT_MAX_DEG == config.EYE_TILT_MIN_DEG:
        return -1.0
    fraction = (deg - config.EYE_TILT_MIN_DEG) / (
        config.EYE_TILT_MAX_DEG - config.EYE_TILT_MIN_DEG
    )
    # Map 0..1 -> -1..+1 in gpiozero value space.
    return fraction * 2.0 - 1.0


class EyeTiltServos:
    """Holds two gpiozero.Servo instances and writes them per frame."""

    def __init__(self) -> None:
        self._left: Optional[object] = None
        self._right: Optional[object] = None
        self._invert: bool = False
        if not _HAVE_GPIO:
            return

        min_pulse = min(
            config.EYE_TILT_NEUTRAL_PULSE_S, config.EYE_TILT_FULL_DROOP_PULSE_S
        )
        max_pulse = max(
            config.EYE_TILT_NEUTRAL_PULSE_S, config.EYE_TILT_FULL_DROOP_PULSE_S
        )
        self._invert = (
            config.EYE_TILT_NEUTRAL_PULSE_S > config.EYE_TILT_FULL_DROOP_PULSE_S
        )
        # Wrap Servo() in try/except: on a non-Pi host (e.g. when running
        # the renderer headlessly on the Jetson for tests) gpiozero may
        # import fine but fail to claim the PWM pin. Fall through silently.
        try:
            self._left = Servo(
                config.EYE_LEFT_TILT_PIN,
                min_pulse_width=min_pulse,
                max_pulse_width=max_pulse,
                initial_value=None,
            )
            self._right = Servo(
                config.EYE_RIGHT_TILT_PIN,
                min_pulse_width=min_pulse,
                max_pulse_width=max_pulse,
                initial_value=None,
            )
        except Exception:
            self._left = None
            self._right = None

    @property
    def available(self) -> bool:
        return self._left is not None and self._right is not None

    def update(self, left_deg: float, right_deg: float) -> None:
        if not self.available:
            return
        lv = _deg_to_value(
            left_deg,
            config.EYE_TILT_NEUTRAL_PULSE_S,
            config.EYE_TILT_FULL_DROOP_PULSE_S,
        )
        rv = _deg_to_value(
            right_deg,
            config.EYE_TILT_NEUTRAL_PULSE_S,
            config.EYE_TILT_FULL_DROOP_PULSE_S,
        )
        if self._invert:
            lv = -lv
            rv = -rv
        self._left.value = lv
        self._right.value = rv

    def detach(self) -> None:
        # `value=None` on gpiozero.Servo stops sending pulses, letting the
        # servo go limp. Useful at shutdown so it doesn't hold position.
        for s in (self._left, self._right):
            if s is not None:
                try:
                    s.value = None
                    s.close()
                except Exception:
                    pass
