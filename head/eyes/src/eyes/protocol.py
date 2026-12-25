"""Serial listener that maps incoming JSON commands to AppState mutations.

Wire format: one JSON object per line, newline-terminated, read from a
CDC ACM USB-gadget serial device (typically /dev/ttyGS0) exposed to the
Jetson over the same USB cable that powers the Pi. Invalid messages are
logged at WARNING and dropped — never crash the renderer.

Thread safety: each AppState attribute write is atomic under CPython's GIL,
and the renderer only reads (never modifies) state shape from outside its
own animation logic, so no lock is needed for stage-3 functionality.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

from . import config
from .states import AppState

LOG = logging.getLogger(__name__)

VALID_STATES = frozenset(
    {"idle", "listening", "thinking", "speaking", "happy", "confused", "asleep", "error"}
)


def _parse_hex_color(value: str) -> tuple[int, int, int]:
    s = value.lstrip("#")
    if len(s) != 6:
        raise ValueError(f"hex color must be 6 hex digits, got {value!r}")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def apply_command(app_state: AppState, cmd: dict[str, Any]) -> None:
    """Apply one parsed command to AppState. Raises ValueError on invalid input."""
    op = cmd.get("cmd")
    if op == "state":
        v = cmd.get("value")
        if v not in VALID_STATES:
            raise ValueError(f"unknown state value: {v!r}")
        app_state.state = v
    elif op == "look":
        a = cmd.get("angle")
        if not isinstance(a, (int, float)) or not (-180.0 <= float(a) <= 180.0):
            raise ValueError(f"look angle out of range: {a!r}")
        app_state.look_angle_deg = float(a)
    elif op == "blink":
        app_state.pending_blink = True
    elif op == "pupil":
        s = cmd.get("size")
        if not isinstance(s, (int, float)) or not (0.0 <= float(s) <= 1.0):
            raise ValueError(f"pupil size out of range: {s!r}")
        app_state.pupil_size = float(s)
    elif op == "color":
        h = cmd.get("hex")
        if not isinstance(h, str):
            raise ValueError("color requires a 'hex' string")
        app_state.iris_color = _parse_hex_color(h)
    elif op == "tilt":
        from . import config as _cfg

        left = cmd.get("left")
        if not isinstance(left, (int, float)):
            raise ValueError(f"tilt requires numeric 'left'; got {left!r}")
        right = cmd.get("right", left)
        if not isinstance(right, (int, float)):
            raise ValueError(f"tilt 'right' must be numeric; got {right!r}")
        for label, val in (("left", left), ("right", right)):
            if not (_cfg.EYE_TILT_MIN_DEG <= float(val) <= _cfg.EYE_TILT_MAX_DEG):
                raise ValueError(
                    f"tilt {label}={val} outside "
                    f"[{_cfg.EYE_TILT_MIN_DEG}, {_cfg.EYE_TILT_MAX_DEG}]"
                )
        app_state.tilt_left_deg = float(left)
        app_state.tilt_right_deg = float(right)
    else:
        raise ValueError(f"unknown command: {op!r}")


def _listener_loop(
    app_state: AppState,
    stop_event: threading.Event,
    device: str,
) -> None:
    # Open lazily and reopen on disconnect. The Jetson cable might not be
    # plugged in at every boot (dev mode), and a USB renumeration on the
    # host side will close our end — we shouldn't crash the renderer.
    while not stop_event.is_set():
        try:
            f = open(device, "rb", buffering=0)
        except OSError as e:
            LOG.warning("eye serial %s unavailable (%s); retrying in 2s", device, e)
            time.sleep(2.0)
            continue
        LOG.info("eye serial listener bound to %s", device)
        try:
            buf = b""
            while not stop_event.is_set():
                # Non-blocking-ish read: rely on the host writing newline-
                # framed JSON. readline() blocks until \n or EOF.
                line = f.readline()
                if not line:
                    # EOF — host closed the port. Reopen.
                    LOG.info("eye serial %s closed by host; reopening", device)
                    break
                buf = line.strip()
                if not buf:
                    continue
                try:
                    cmd = json.loads(buf.decode("utf-8", errors="replace"))
                    if not isinstance(cmd, dict):
                        raise ValueError("payload is not a JSON object")
                    apply_command(app_state, cmd)
                    LOG.debug("applied %s", cmd)
                except (json.JSONDecodeError, ValueError) as e:
                    LOG.warning("ignoring bad command %r (%s)", buf, e)
        except OSError as e:
            LOG.warning("eye serial read error on %s: %s; reopening", device, e)
        finally:
            try:
                f.close()
            except Exception:
                pass
            # Brief settle before reopen to avoid a tight retry loop.
            time.sleep(0.5)


def start_listener(
    app_state: AppState,
    device: str = config.SERIAL_DEVICE,
) -> tuple[threading.Thread, threading.Event]:
    """Spawn a daemon thread running the serial listener. Returns (thread, stop_event)."""
    stop = threading.Event()
    thread = threading.Thread(
        target=_listener_loop,
        args=(app_state, stop, device),
        name="eyes-serial-listener",
        daemon=True,
    )
    thread.start()
    return thread, stop
