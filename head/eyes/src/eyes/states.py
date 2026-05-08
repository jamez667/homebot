"""Eye state model + per-state pygame renderers.

Visual layering, outermost to innermost:
    background (black) -> sclera -> iris -> iris inner ring -> pupil -> highlight
                                                                       -> eyelids (top/bottom)

`AppState` holds the externally-controllable parameters (state name, gaze,
pupil size, iris color, pending blink). The protocol listener mutates it;
the renderer reads it. Each state has its own renderer instance that owns
animation-internal state (saccade target, blink phase, etc.) — that lives
outside AppState because external callers never need to see or set it.
"""

from __future__ import annotations

import dataclasses
import math
import random
from typing import Protocol

import pygame

from . import config

# --- Public state model ----------------------------------------------------


@dataclasses.dataclass
class AppState:
    """Mutable rendering state. Mutated by protocol listener; read by renderer."""

    state: str = "idle"
    look_angle_deg: float = 0.0  # -180..180; 0 = forward
    pupil_size: float | None = None  # 0=pinpoint, 1=wide; None = state's default
    iris_color: tuple[int, int, int] = (58, 122, 255)
    pending_blink: bool = False
    # Per-eye tilt servos. 0 = level, max EYE_TILT_MAX_DEG = full Wall-E droop.
    # Drive both physical servos AND offset LCD pupil downwards to match.
    tilt_left_deg: float = 0.0
    tilt_right_deg: float = 0.0


# --- Drawing primitives ----------------------------------------------------

_W = config.DISPLAY_WIDTH
_H = config.DISPLAY_HEIGHT
_CENTER = (_W // 2, _H // 2)
_SCLERA_R = 115
_IRIS_R = 70
_PUPIL_MIN = 10
_PUPIL_MAX = 36
_GAZE_MAX_PX = 30


def _eye_offset_from_angle(angle_deg: float) -> tuple[float, float]:
    a = math.radians(angle_deg)
    return (math.sin(a), 0.0)


def _draw_eye(
    surf: pygame.Surface,
    *,
    iris_color: tuple[int, int, int],
    pupil_size: float,
    gaze: tuple[float, float],
    eyelid_top: float = 0.0,
    eyelid_bottom: float = 0.0,
    squint: float = 0.0,
    tilt_deg: float = 0.0,
) -> None:
    surf.fill((0, 0, 0))
    pygame.draw.circle(surf, (240, 235, 230), _CENTER, _SCLERA_R)

    # Physical eye-servo droop (0..MAX_DEG) translates to a downward LCD
    # pupil offset so the on-screen and physical gaze stay synced.
    if config.EYE_TILT_MAX_DEG > 0:
        tilt_offset_y = (
            max(0.0, min(config.EYE_TILT_MAX_DEG, tilt_deg))
            / config.EYE_TILT_MAX_DEG
        ) * 0.6
    else:
        tilt_offset_y = 0.0

    cx = _CENTER[0] + int(gaze[0] * _GAZE_MAX_PX)
    cy = _CENTER[1] + int((gaze[1] + tilt_offset_y) * _GAZE_MAX_PX)
    pygame.draw.circle(surf, iris_color, (cx, cy), _IRIS_R)
    inner = tuple(max(0, c - 80) for c in iris_color)
    pygame.draw.circle(surf, inner, (cx, cy), _IRIS_R - 6, width=4)

    pupil_size = max(0.0, min(1.0, pupil_size))
    pr = int(_PUPIL_MIN + (_PUPIL_MAX - _PUPIL_MIN) * pupil_size)
    pygame.draw.circle(surf, (0, 0, 0), (cx, cy), pr)
    if pr > 6:
        hr = max(2, pr // 5)
        pygame.draw.circle(surf, (255, 255, 255), (cx - pr // 3, cy - pr // 3), hr)

    eyelid_top = max(eyelid_top, squint * 0.4)
    eyelid_bottom = max(eyelid_bottom, squint * 0.4)
    if eyelid_top > 0:
        h = int(_H * 0.55 * eyelid_top)
        pygame.draw.rect(surf, (0, 0, 0), (0, 0, _W, h))
    if eyelid_bottom > 0:
        h = int(_H * 0.55 * eyelid_bottom)
        pygame.draw.rect(surf, (0, 0, 0), (0, _H - h, _W, h))


def _ease(current: float, target: float, dt: float, tau: float) -> float:
    if tau <= 0:
        return target
    return current + (target - current) * (1.0 - math.exp(-dt / tau))


def _step_blink(
    *,
    t: float,
    dt: float,
    next_blink: float,
    phase: float,
    blink_duration: float,
    interval_range: tuple[float, float],
    rng: random.Random,
    pending: bool = False,
) -> tuple[float, float, float, bool]:
    """Advance a blink animation. Returns (next_blink, phase, eyelid, consumed_pending)."""
    consumed = False
    if phase < 0 and (pending or t >= next_blink):
        phase = 0.0
        next_blink = t + rng.uniform(*interval_range)
        if pending:
            consumed = True

    if phase < 0:
        return next_blink, phase, 0.0, consumed

    phase += dt
    if phase >= blink_duration:
        return next_blink, -1.0, 0.0, consumed
    half = blink_duration / 2
    eyelid = phase / half if phase < half else 1.0 - (phase - half) / half
    return next_blink, phase, eyelid, consumed


# --- Renderer protocol ----------------------------------------------------


class StateRenderer(Protocol):
    def render(
        self,
        left: pygame.Surface,
        right: pygame.Surface,
        app_state: AppState,
        t: float,
        dt: float,
    ) -> None: ...


# --- State renderers ------------------------------------------------------


class IdleRenderer:
    """Slow random saccades, blinks every 4-8s, gentle pupil breathing."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._gaze = (0.0, 0.0)
        self._gaze_target = (0.0, 0.0)
        self._next_saccade = 0.0
        self._next_blink = 4.0
        self._blink_phase = -1.0

    def _maybe_pick_saccade(self, t: float) -> None:
        if t < self._next_saccade:
            return
        radius = self._rng.triangular(0.0, 0.85, 0.25)
        angle = self._rng.uniform(0.0, math.tau)
        self._gaze_target = (
            math.cos(angle) * radius,
            math.sin(angle) * radius * 0.6,
        )
        self._next_saccade = t + self._rng.uniform(1.5, 3.5)

    def render(self, left, right, app_state, t, dt):
        self._maybe_pick_saccade(t)
        self._gaze = (
            _ease(self._gaze[0], self._gaze_target[0], dt, 0.18),
            _ease(self._gaze[1], self._gaze_target[1], dt, 0.18),
        )
        self._next_blink, self._blink_phase, eyelid, consumed = _step_blink(
            t=t, dt=dt,
            next_blink=self._next_blink, phase=self._blink_phase,
            blink_duration=0.18, interval_range=(4.0, 8.0),
            rng=self._rng, pending=app_state.pending_blink,
        )
        if consumed:
            app_state.pending_blink = False
        pupil = (
            app_state.pupil_size
            if app_state.pupil_size is not None
            else 0.45 + 0.10 * math.sin(t * 0.6)
        )
        for surf, tilt in zip(
            (left, right),
            (app_state.tilt_left_deg, app_state.tilt_right_deg),
        ):
            _draw_eye(
                surf,
                iris_color=app_state.iris_color,
                pupil_size=pupil,
                gaze=self._gaze,
                eyelid_top=eyelid,
                eyelid_bottom=eyelid,
                tilt_deg=tilt,
            )


class ListeningRenderer:
    """Pupils dilated, eyes wide open, gaze tracks app_state.look_angle_deg."""

    def __init__(self) -> None:
        self._gaze = (0.0, 0.0)

    def render(self, left, right, app_state, t, dt):
        target = _eye_offset_from_angle(app_state.look_angle_deg)
        self._gaze = (
            _ease(self._gaze[0], target[0], dt, 0.10),
            _ease(self._gaze[1], target[1], dt, 0.10),
        )
        pupil = app_state.pupil_size if app_state.pupil_size is not None else 0.85
        for surf, tilt in zip(
            (left, right),
            (app_state.tilt_left_deg, app_state.tilt_right_deg),
        ):
            _draw_eye(
                surf,
                iris_color=app_state.iris_color,
                pupil_size=pupil,
                gaze=self._gaze,
                eyelid_top=0.0,
                eyelid_bottom=0.0,
                tilt_deg=tilt,
            )


class ThinkingRenderer:
    """Drift up-and-left with subtle motion, slight squint, slow blinks."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._gaze = (0.0, 0.0)
        self._next_blink = 8.0
        self._blink_phase = -1.0

    def render(self, left, right, app_state, t, dt):
        target = (
            -0.5 + 0.10 * math.sin(t * 0.45),
            -0.4 + 0.05 * math.cos(t * 0.30),
        )
        self._gaze = (
            _ease(self._gaze[0], target[0], dt, 0.55),
            _ease(self._gaze[1], target[1], dt, 0.55),
        )
        self._next_blink, self._blink_phase, eyelid, _ = _step_blink(
            t=t, dt=dt,
            next_blink=self._next_blink, phase=self._blink_phase,
            blink_duration=0.22, interval_range=(6.0, 12.0),
            rng=self._rng,
        )
        pupil = app_state.pupil_size if app_state.pupil_size is not None else 0.40
        for surf, tilt in zip(
            (left, right),
            (app_state.tilt_left_deg, app_state.tilt_right_deg),
        ):
            _draw_eye(
                surf,
                iris_color=app_state.iris_color,
                pupil_size=pupil,
                gaze=self._gaze,
                eyelid_top=eyelid,
                eyelid_bottom=eyelid,
                squint=0.20,
                tilt_deg=tilt,
            )


class SpeakingRenderer:
    """Subtle pupil twitches synced to a fake mouth-movement waveform."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._noise = 0.0
        self._next_noise = 0.0

    def render(self, left, right, app_state, t, dt):
        if t >= self._next_noise:
            self._noise = self._rng.uniform(-0.06, 0.06)
            self._next_noise = t + self._rng.uniform(0.05, 0.12)
        base = app_state.pupil_size if app_state.pupil_size is not None else 0.50
        pupil = max(0.0, min(1.0, base + 0.08 * math.sin(t * 5.0) + self._noise))
        gaze = (0.04 * math.sin(t * 3.0) + self._noise * 0.4, 0.03 * math.sin(t * 2.5))
        for surf, tilt in zip(
            (left, right),
            (app_state.tilt_left_deg, app_state.tilt_right_deg),
        ):
            _draw_eye(
                surf,
                iris_color=app_state.iris_color,
                pupil_size=pupil,
                gaze=gaze,
                eyelid_top=0.0,
                eyelid_bottom=0.0,
                tilt_deg=tilt,
            )


class HappyRenderer:
    """Smile-shaped opening: heavy bottom eyelid + slight top, small bright pupils."""

    def render(self, left, right, app_state, t, dt):
        pupil = app_state.pupil_size if app_state.pupil_size is not None else 0.22
        for surf, tilt in zip(
            (left, right),
            (app_state.tilt_left_deg, app_state.tilt_right_deg),
        ):
            _draw_eye(
                surf,
                iris_color=app_state.iris_color,
                pupil_size=pupil,
                gaze=(0.0, -0.10),  # look slightly up
                eyelid_top=0.10,
                eyelid_bottom=0.65,
                tilt_deg=tilt,
            )


class ConfusedRenderer:
    """Asymmetric — left eye slightly wider; per-eye vertical gaze offset."""

    def render(self, left, right, app_state, t, dt):
        pupil = app_state.pupil_size if app_state.pupil_size is not None else 0.45
        wobble = 0.04 * math.sin(t * 1.2)
        _draw_eye(
            left,
            iris_color=app_state.iris_color,
            pupil_size=pupil,
            gaze=(0.05 + wobble, -0.18),
            eyelid_top=0.0,
            eyelid_bottom=0.0,
            tilt_deg=app_state.tilt_left_deg,
        )
        _draw_eye(
            right,
            iris_color=app_state.iris_color,
            pupil_size=pupil,
            gaze=(-0.05 + wobble, 0.10),
            eyelid_top=0.22,
            eyelid_bottom=0.05,
            squint=0.12,
            tilt_deg=app_state.tilt_right_deg,
        )


class AsleepRenderer:
    """Eyelids fully closed with a slow breathing rise-and-fall."""

    def render(self, left, right, app_state, t, dt):
        # Closed-eye look: black background + a flat horizontal "eyelid line"
        # ellipse where the lids meet. The breath term shifts the line a few
        # pixels for a slow rise-and-fall.
        breath_px = int(4 * math.sin(t * 0.85))
        line_color = (210, 200, 195)
        cy = _CENTER[1] + breath_px
        for surf in (left, right):
            surf.fill((0, 0, 0))
            pygame.draw.ellipse(
                surf, line_color, pygame.Rect(_CENTER[0] - 60, cy - 4, 120, 8)
            )


class ErrorRenderer:
    """Red iris (overrides app_state color), glitchy stuttering pupil position."""

    _RED = (255, 70, 70)
    _RED_FLASH = (255, 200, 200)

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self._jitter = (0.0, 0.0)
        self._next_jitter = 0.0

    def render(self, left, right, app_state, t, dt):
        if t >= self._next_jitter:
            self._jitter = (
                self._rng.uniform(-0.40, 0.40),
                self._rng.uniform(-0.30, 0.30),
            )
            self._next_jitter = t + self._rng.uniform(0.05, 0.20)
        # Brief flash every ~1.1s, ~40ms long
        flash = (t * 9.0) % 1.0 < 0.04
        color = self._RED_FLASH if flash else self._RED
        pupil = app_state.pupil_size if app_state.pupil_size is not None else 0.5
        for surf, tilt in zip(
            (left, right),
            (app_state.tilt_left_deg, app_state.tilt_right_deg),
        ):
            _draw_eye(
                surf,
                iris_color=color,
                pupil_size=pupil,
                gaze=self._jitter,
                eyelid_top=0.0,
                eyelid_bottom=0.0,
                tilt_deg=tilt,
            )


# --- Dispatch table --------------------------------------------------------


def build_renderers() -> dict[str, StateRenderer]:
    return {
        "idle": IdleRenderer(),
        "listening": ListeningRenderer(),
        "thinking": ThinkingRenderer(),
        "speaking": SpeakingRenderer(),
        "happy": HappyRenderer(),
        "confused": ConfusedRenderer(),
        "asleep": AsleepRenderer(),
        "error": ErrorRenderer(),
    }
