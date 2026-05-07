#!/usr/bin/env python3
"""Standalone smoke test for the dual GC9A01 displays.

Run on the Pi Zero 2 W after wiring + venv setup:

    cd ~/homebot/head/eyes
    .venv/bin/python scripts/test_displays.py

Expected sequence:
  1. Both eyes flash red, green, blue, white (1s each)
  2. Left eye solid red, right eye solid blue (3s) -- verifies CS routing
  3. Horizontal red->blue gradient on both (3s)
  4. Both eyes go black, script exits
"""

from __future__ import annotations

import sys
import time

import numpy as np

from eyes.display import DualDisplay, rgb888_to_rgb565_be


def gradient_frame(width: int, height: int) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[..., 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    arr[..., 2] = np.linspace(255, 0, width, dtype=np.uint8)[None, :]
    return rgb888_to_rgb565_be(arr)


def solid_frame(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    arr = np.empty((height, width, 3), dtype=np.uint8)
    arr[..., 0] = rgb[0]
    arr[..., 1] = rgb[1]
    arr[..., 2] = rgb[2]
    return rgb888_to_rgb565_be(arr)


def main() -> int:
    print("opening displays...")
    with DualDisplay() as d:
        print("displays initialized; running tests")

        for name, rgb in [
            ("red", (255, 0, 0)),
            ("green", (0, 255, 0)),
            ("blue", (0, 0, 255)),
            ("white", (255, 255, 255)),
        ]:
            print(f"  both eyes -> {name}")
            d.fill_color(rgb)
            time.sleep(1.0)

        print("  left=red, right=blue (verifies CS routing)")
        red = solid_frame(d.width, d.height, (255, 0, 0))
        blue = solid_frame(d.width, d.height, (0, 0, 255))
        d.push_left(red)
        d.push_right(blue)
        time.sleep(3.0)

        print("  horizontal red->blue gradient on both")
        grad = gradient_frame(d.width, d.height)
        d.push_left(grad)
        d.push_right(grad)
        time.sleep(3.0)

        print("  black; done")
        d.fill_color((0, 0, 0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
