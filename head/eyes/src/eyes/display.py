"""GC9A01 dual-display driver.

We use spidev + a numpy framebuffer rather than luma.lcd because:
  - luma.lcd's GC9A01 support is third-party and patchy
  - dual-display with shared DC/RST and per-display CS fits spidev's
    bus/device model directly (one /dev/spidevB.D handle per panel)
  - pushing a pygame-rendered surface is then a single bulk SPI write
"""

from __future__ import annotations

import time
from types import TracebackType

import numpy as np
import spidev
from gpiozero import OutputDevice

from . import config

# GC9A01 panel init sequence. The register values are vendor magic
# from the GC9A01 datasheet; the same sequence is used by most public
# drivers (Adafruit CircuitPython, russhughes/gc9a01_mpy, etc.).
_INIT_SEQUENCE: list[tuple[int, bytes]] = [
    (0xEF, b""),
    (0xEB, bytes([0x14])),
    (0xFE, b""),
    (0xEF, b""),
    (0xEB, bytes([0x14])),
    (0x84, bytes([0x40])),
    (0x85, bytes([0xFF])),
    (0x86, bytes([0xFF])),
    (0x87, bytes([0xFF])),
    (0x88, bytes([0x0A])),
    (0x89, bytes([0x21])),
    (0x8A, bytes([0x00])),
    (0x8B, bytes([0x80])),
    (0x8C, bytes([0x01])),
    (0x8D, bytes([0x01])),
    (0x8E, bytes([0xFF])),
    (0x8F, bytes([0xFF])),
    (0xB6, bytes([0x00, 0x20])),
    # MADCTL (0x36) is applied per-panel by _init_panel() so each eye can
    # be rotated independently. See _rotation_to_madctl() below.
    (0x3A, bytes([0x05])),  # COLMOD: 16 bits/pixel (RGB565)
    (0x90, bytes([0x08, 0x08, 0x08, 0x08])),
    (0xBD, bytes([0x06])),
    (0xBC, bytes([0x00])),
    (0xFF, bytes([0x60, 0x01, 0x04])),
    (0xC3, bytes([0x13])),
    (0xC4, bytes([0x13])),
    (0xC9, bytes([0x22])),
    (0xBE, bytes([0x11])),
    (0xE1, bytes([0x10, 0x0E])),
    (0xDF, bytes([0x21, 0x0C, 0x02])),
    (0xF0, bytes([0x45, 0x09, 0x08, 0x08, 0x26, 0x2A])),
    (0xF1, bytes([0x43, 0x70, 0x72, 0x36, 0x37, 0x6F])),
    (0xF2, bytes([0x45, 0x09, 0x08, 0x08, 0x26, 0x2A])),
    (0xF3, bytes([0x43, 0x70, 0x72, 0x36, 0x37, 0x6F])),
    (0xED, bytes([0x1B, 0x0B])),
    (0xAE, bytes([0x77])),
    (0xCD, bytes([0x63])),
    (0x70, bytes([0x07, 0x07, 0x04, 0x0E, 0x0F, 0x09, 0x07, 0x08, 0x03])),
    (0xE8, bytes([0x34])),
    (
        0x62,
        bytes(
            [0x18, 0x0D, 0x71, 0xED, 0x70, 0x70, 0x18, 0x0F, 0x71, 0xEF, 0x70, 0x70]
        ),
    ),
    (
        0x63,
        bytes(
            [0x18, 0x11, 0x71, 0xF1, 0x70, 0x70, 0x18, 0x13, 0x71, 0xF3, 0x70, 0x70]
        ),
    ),
    (0x64, bytes([0x28, 0x29, 0xF1, 0x01, 0xF1, 0x00, 0x07])),
    (0x66, bytes([0x3C, 0x00, 0xCD, 0x67, 0x45, 0x45, 0x10, 0x00, 0x00, 0x00])),
    (0x67, bytes([0x00, 0x3C, 0x00, 0x00, 0x00, 0x01, 0x54, 0x10, 0x32, 0x98])),
    (0x74, bytes([0x10, 0x85, 0x80, 0x00, 0x00, 0x4E, 0x00])),
    (0x98, bytes([0x3E, 0x07])),
    (0x35, b""),  # tearing effect line on
    (0x21, b""),  # display inversion on
    (0x11, b""),  # sleep out
]
_SLEEP_AFTER_SLEEP_OUT_S = 0.120
_DISPLAY_ON = (0x29, b"")
_SLEEP_AFTER_DISPLAY_ON_S = 0.020


_MADCTL_BGR = 0x08
_MADCTL_MY = 0x80
_MADCTL_MX = 0x40
_MADCTL_MV = 0x20


def _rotation_to_madctl(deg: int) -> int:
    """Map a 0/90/180/270 rotation to a GC9A01 MADCTL byte (BGR preserved)."""
    if deg == 0:
        return _MADCTL_BGR
    if deg == 90:
        return _MADCTL_MV | _MADCTL_MX | _MADCTL_BGR
    if deg == 180:
        return _MADCTL_MY | _MADCTL_MX | _MADCTL_BGR
    if deg == 270:
        return _MADCTL_MV | _MADCTL_MY | _MADCTL_BGR
    raise ValueError(f"rotation must be 0/90/180/270, got {deg}")


def rgb888_to_rgb565_be(arr: np.ndarray) -> bytes:
    """Convert an (H, W, 3) uint8 RGB array to big-endian RGB565 bytes."""
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError("expected (H, W, 3) uint8 array")
    r = (arr[..., 0].astype(np.uint16) >> 3) & 0x1F
    g = (arr[..., 1].astype(np.uint16) >> 2) & 0x3F
    b = (arr[..., 2].astype(np.uint16) >> 3) & 0x1F
    rgb565 = (r << 11) | (g << 5) | b
    return rgb565.byteswap().tobytes()


class DualDisplay:
    """Drives two GC9A01 panels on SPI0 with shared DC/RST and per-panel CS."""

    def __init__(
        self,
        spi_bus: int = config.SPI_BUS,
        spi_dev_left: int = config.SPI_DEV_LEFT,
        spi_dev_right: int = config.SPI_DEV_RIGHT,
        spi_hz: int = config.SPI_HZ,
        dc_pin: int = config.DC_PIN,
        rst_pin: int = config.RST_PIN,
        width: int = config.DISPLAY_WIDTH,
        height: int = config.DISPLAY_HEIGHT,
        left_rotation_deg: int = config.LEFT_DISPLAY_ROTATION_DEG,
        right_rotation_deg: int = config.RIGHT_DISPLAY_ROTATION_DEG,
    ) -> None:
        self.width = width
        self.height = height
        self._left_madctl = _rotation_to_madctl(left_rotation_deg)
        self._right_madctl = _rotation_to_madctl(right_rotation_deg)

        self._dc = OutputDevice(dc_pin, initial_value=False)
        self._rst = OutputDevice(rst_pin, initial_value=True)

        self._left = self._open_spi(spi_bus, spi_dev_left, spi_hz)
        self._right = self._open_spi(spi_bus, spi_dev_right, spi_hz)

    @staticmethod
    def _open_spi(bus: int, dev: int, hz: int) -> spidev.SpiDev:
        spi = spidev.SpiDev()
        spi.open(bus, dev)
        spi.max_speed_hz = hz
        spi.mode = 0
        return spi

    def init(self) -> None:
        self._reset()
        self._init_panel(self._left, self._left_madctl)
        self._init_panel(self._right, self._right_madctl)

    def _reset(self) -> None:
        self._rst.on()
        time.sleep(0.010)
        self._rst.off()
        time.sleep(0.010)
        self._rst.on()
        time.sleep(0.150)

    def _write_cmd(self, spi: spidev.SpiDev, cmd: int, data: bytes = b"") -> None:
        self._dc.off()
        spi.writebytes2([cmd])
        if data:
            self._dc.on()
            spi.writebytes2(data)

    def _init_panel(self, spi: spidev.SpiDev, madctl: int) -> None:
        for cmd, data in _INIT_SEQUENCE:
            self._write_cmd(spi, cmd, data)
        self._write_cmd(spi, 0x36, bytes([madctl]))
        time.sleep(_SLEEP_AFTER_SLEEP_OUT_S)
        self._write_cmd(spi, *_DISPLAY_ON)
        time.sleep(_SLEEP_AFTER_DISPLAY_ON_S)

    def _set_window(
        self, spi: spidev.SpiDev, x0: int, y0: int, x1: int, y1: int
    ) -> None:
        self._write_cmd(spi, 0x2A, bytes([x0 >> 8, x0 & 0xFF, x1 >> 8, x1 & 0xFF]))
        self._write_cmd(spi, 0x2B, bytes([y0 >> 8, y0 & 0xFF, y1 >> 8, y1 & 0xFF]))
        self._write_cmd(spi, 0x2C)

    def push_frame(self, spi: spidev.SpiDev, frame_rgb565_be: bytes) -> None:
        expected = self.width * self.height * 2
        if len(frame_rgb565_be) != expected:
            raise ValueError(
                f"frame must be {expected} bytes, got {len(frame_rgb565_be)}"
            )
        self._set_window(spi, 0, 0, self.width - 1, self.height - 1)
        self._dc.on()
        # spidev.writebytes2 splits into bufsiz-sized transfers automatically.
        spi.writebytes2(frame_rgb565_be)

    def push_left(self, frame_rgb565_be: bytes) -> None:
        self.push_frame(self._left, frame_rgb565_be)

    def push_right(self, frame_rgb565_be: bytes) -> None:
        self.push_frame(self._right, frame_rgb565_be)

    def fill_color(self, rgb: tuple[int, int, int]) -> None:
        r, g, b = rgb
        v = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)
        arr = np.full((self.height, self.width), v, dtype=np.uint16)
        buf = arr.byteswap().tobytes()
        self.push_left(buf)
        self.push_right(buf)

    def close(self) -> None:
        for spi in (self._left, self._right):
            try:
                spi.close()
            except Exception:
                pass
        self._dc.close()
        self._rst.close()

    def __enter__(self) -> DualDisplay:
        self.init()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
