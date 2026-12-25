"""Animation main loop.

Single-process design: a daemon thread runs the serial protocol listener
and mutates `AppState`; the main thread renders frames at TARGET_FPS and pushes
them to the GC9A01 displays via SPI (or, in `--headless-frames` mode, dumps
PNGs to disk for visual inspection without hardware).
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import numpy as np
import pygame

from . import config
from .display import DualDisplay, rgb888_to_rgb565_be
from .protocol import VALID_STATES, start_listener
from .states import AppState, build_renderers
from .tilt_servos import EyeTiltServos

LOG = logging.getLogger(__name__)


def _surface_to_rgb565_be(surf: pygame.Surface) -> bytes:
    raw = pygame.image.tobytes(surf, "RGB")
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(
        config.DISPLAY_HEIGHT, config.DISPLAY_WIDTH, 3
    )
    return rgb888_to_rgb565_be(arr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="homebot eye renderer")
    parser.add_argument(
        "--headless-frames",
        type=int,
        default=0,
        help="Render N frames to PNGs (no SPI push) and exit. 0 = run forever.",
    )
    parser.add_argument(
        "--headless-output",
        type=Path,
        default=Path("/tmp/eyes-frames"),
        help="Directory to write PNG frames into.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Skip SPI display init/push (for dev on a non-Pi machine).",
    )
    parser.add_argument(
        "--no-listener",
        action="store_true",
        help="Skip starting the serial listener (useful for offline testing).",
    )
    parser.add_argument(
        "--state",
        choices=sorted(VALID_STATES),
        help="Force a starting state instead of 'idle'. Useful with --headless-frames.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=config.TARGET_FPS,
        help=f"Target frame rate (default {config.TARGET_FPS}).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # SDL needs a video driver. The dummy driver creates surfaces in memory
    # only — works on a headless Pi or a Jetson with no X session.
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()

    left = pygame.Surface((config.DISPLAY_WIDTH, config.DISPLAY_HEIGHT))
    right = pygame.Surface((config.DISPLAY_WIDTH, config.DISPLAY_HEIGHT))
    app_state = AppState()
    if args.state:
        app_state.state = args.state
    renderers = build_renderers()

    use_display = not args.no_display and args.headless_frames == 0
    displays: DualDisplay | None = None
    if use_display:
        displays = DualDisplay()
        displays.init()

    # Eye-tilt servos. Init is a no-op on hosts without working PWM
    # (Jetson testing, --headless-frames runs); falls through silently
    # in EyeTiltServos.__init__.
    tilt_servos = EyeTiltServos()
    if tilt_servos.available:
        LOG.info("eye-tilt servos ready (pins %d, %d)",
                 config.EYE_LEFT_TILT_PIN, config.EYE_RIGHT_TILT_PIN)
    else:
        LOG.info("eye-tilt servos not available on this host (skipping)")

    listener_stop = None
    if not args.no_listener:
        _, listener_stop = start_listener(app_state)

    if args.headless_frames > 0:
        args.headless_output.mkdir(parents=True, exist_ok=True)

    LOG.info("entering render loop")

    clock = pygame.time.Clock()
    t_start = time.monotonic()
    last_t = t_start
    frame_idx = 0

    # Signal handling note: importing pygame (via the SDL2 binding) installs
    # native SIGINT/SIGTERM handlers AND spawns an SDL timer thread, in a
    # way that prevents Python's signal.signal/sigwait from reliably handling
    # those signals. We rely on KeyboardInterrupt for Ctrl-C in interactive
    # runs, and on systemd's TimeoutStopSec -> SIGKILL fallback for service
    # stops. The renderer holds no critical state that needs cleanup.
    try:
        while True:
            now = time.monotonic()
            t = now - t_start
            dt = max(1e-4, now - last_t)
            last_t = now

            renderer = renderers.get(app_state.state, renderers["idle"])
            renderer.render(left, right, app_state, t, dt)

            # Drive the physical eye-tilt servos from the latest AppState.
            # No-op if not on a Pi or PWM init failed earlier.
            tilt_servos.update(app_state.tilt_left_deg, app_state.tilt_right_deg)

            if displays is not None:
                displays.push_left(_surface_to_rgb565_be(left))
                displays.push_right(_surface_to_rgb565_be(right))

            if args.headless_frames > 0:
                pygame.image.save(
                    left, str(args.headless_output / f"left_{frame_idx:04d}.png")
                )
                pygame.image.save(
                    right, str(args.headless_output / f"right_{frame_idx:04d}.png")
                )
                if frame_idx + 1 >= args.headless_frames:
                    break

            frame_idx += 1
            clock.tick(args.fps)
    except KeyboardInterrupt:
        LOG.info("interrupted, shutting down")
    finally:
        if listener_stop is not None:
            listener_stop.set()
        pygame.quit()
        if displays is not None:
            displays.close()
        tilt_servos.detach()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
