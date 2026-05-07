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
