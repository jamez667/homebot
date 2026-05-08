# eyes

Animated LCD eyes for the head of homebot. Runs on a Raspberry Pi Zero 2 W
inside the head, drives 2× GC9A01 240×240 round LCDs over SPI, and listens
for state commands over UDP from the Jetson.

## Architecture

Single Python process. Main thread renders frames at 30 fps with pygame
(headless, dummy SDL video driver) and pushes each frame to the displays
via SPI. A daemon thread runs the UDP listener and mutates the shared
`AppState`; the renderer reads it each frame.

```
homebot/head/eyes/
├── pyproject.toml
├── README.md (this file)
├── src/eyes/
│   ├── __main__.py     # python -m eyes entry
│   ├── config.py       # pin assignments, SPI clock, UDP port, FPS
│   ├── display.py      # GC9A01 dual-display driver (spidev + numpy)
│   ├── states.py       # AppState + 8 per-state pygame renderers
│   ├── protocol.py     # UDP listener, JSON command parser
│   └── renderer.py     # main loop, headless mode, --state preview
├── systemd/
│   └── eyes.service    # systemd unit (installed by install.sh)
└── scripts/
    ├── install.sh      # venv + deps + SPI + systemd unit
    └── test_displays.py  # standalone driver smoke test
```

## Hardware

- Raspberry Pi Zero 2 W, Raspberry Pi OS Lite (Bookworm 64-bit)
- 2× GC9A01 240×240 round LCDs sharing SPI0 + DC + RST, with separate CS

### Pinout (BCM)

| Signal           | GPIO    | Notes                       |
|------------------|---------|-----------------------------|
| MOSI             | GPIO 10 | SPI0 MOSI, shared           |
| SCLK             | GPIO 11 | SPI0 SCLK, shared           |
| DC               | GPIO 25 | Shared between both eyes    |
| RST              | GPIO 27 | Shared between both eyes    |
| Left eye CS      | GPIO  8 | SPI0 CE0 (`/dev/spidev0.0`) |
| Right eye CS     | GPIO  7 | SPI0 CE1 (`/dev/spidev0.1`) |
| Left eye tilt    | GPIO 18 | PWM0, DSPower DS-S007M servo |
| Right eye tilt   | GPIO 19 | PWM1, DSPower DS-S007M servo |
| BL               | 3.3 V   | Both backlights, always on  |
| VCC (LCDs)       | 3.3 V   |                             |
| Servo V+         | 5 V external rail | NOT Pi Zero's 5 V (brown-out risk) |
| GND              | GND     | Common with Pi Zero + servo PSU |

Hardware chip-select is asserted by the SPI peripheral on each transfer;
software does not toggle CE0/CE1.

## Install

On the Pi (one-time):

```bash
cd ~/homebot/head/eyes
bash scripts/install.sh
```

That handles apt deps (`python3-venv`, `python3-dev`, `libsdl2-2.0-0`,
`liblgpio-dev`, `swig`), creates the venv, installs the eyes package
editable, enables SPI in firmware via `raspi-config`, and installs the
systemd unit at `/etc/systemd/system/eyes.service` **without** enabling it.

To enable + start as a service:

```bash
sudo systemctl enable --now eyes.service
journalctl -u eyes.service -f          # follow logs
```

## Run manually

After `install.sh`:

```bash
cd ~/homebot/head/eyes

# Full mode: SPI push + UDP listener
.venv/bin/python -m eyes

# Headless: drop frames as PNGs, no SPI, no UDP listener
.venv/bin/python -m eyes \
    --headless-frames 60 \
    --headless-output /tmp/eyes-frames \
    --no-display \
    --no-listener

# Preview a single non-default state in headless mode
.venv/bin/python -m eyes --state listening --headless-frames 30 \
    --no-display --no-listener
```

`--no-display` skips SPI init (useful for development on a non-Pi).
`--no-listener` skips the UDP socket bind (useful for repeated headless
runs that would otherwise collide on port 5005).

## Smoke-test the displays without the renderer

```bash
.venv/bin/python scripts/test_displays.py
```

Cycles both eyes through red / green / blue / white, then left=red and
right=blue (verifies CS routing), then a horizontal gradient, then black.
Bypasses pygame entirely — useful for confirming the panels and wiring
work before bringing up the renderer.

## UDP command protocol

Listener: `0.0.0.0:5005`. Each datagram is one JSON object, optionally
newline-terminated. Invalid messages are logged at WARNING and dropped.

```json
{"cmd": "state", "value": "idle"}
{"cmd": "state", "value": "listening"}
{"cmd": "state", "value": "thinking"}
{"cmd": "state", "value": "speaking"}
{"cmd": "state", "value": "happy"}
{"cmd": "state", "value": "confused"}
{"cmd": "state", "value": "asleep"}
{"cmd": "state", "value": "error"}
{"cmd": "look", "angle": 45}        // -180..180; 0 = forward
{"cmd": "blink"}                    // single blink, applied at next opportunity
{"cmd": "pupil", "size": 0.5}       // 0 = pinpoint, 1 = wide; clears when state changes if you don't re-send
{"cmd": "color", "hex": "#3A7AFF"}  // iris color; ignored by `error` (always red)
{"cmd": "tilt", "left": 10, "right": 25}  // per-eye downward tilt 0..25 deg
                                          // (drives DS-S007M servo + LCD pupil offset)
```

Quick test from any machine on the network:

```bash
echo '{"cmd":"state","value":"happy"}' | nc -u -w1 homeeyes.local 5005
```

## States

| State      | Behaviour                                                                |
|------------|--------------------------------------------------------------------------|
| `idle`     | Slow random saccades, blinks every 4–8 s, gentle pupil breathing         |
| `listening`| Pupils dilated, eyes wide open, gaze tracks last `look` angle, no blinks |
| `thinking` | Drifts up-and-left with subtle motion, slight squint, slow blinks        |
| `speaking` | Subtle pupil twitches synced to a fake mouth-movement waveform           |
| `happy`    | Smile-shaped opening (heavy bottom eyelid), small bright pupils          |
| `confused` | Asymmetric: left eye wider + looks up, right eye narrower + looks down   |
| `asleep`   | Eyelids closed (horizontal eyelid line ellipse), slow breathing rise/fall|
| `error`    | Red iris (overrides `color`), glitchy stuttering pupil position          |

## Troubleshooting

- **Left/right eyes swapped:** cross the CS wires, or swap `SPI_DEV_LEFT` /
  `SPI_DEV_RIGHT` in `src/eyes/config.py`.
- **Wrong colors (e.g. green where red should be):** flip `MADCTL` (the
  `0x36` register) in `_INIT_SEQUENCE` in `src/eyes/display.py` from
  `0x08` to `0x00`.
- **Both eyes blank:** check DC + RST wiring first (shared, single break
  takes both panels offline), then SPI MOSI / SCLK.
- **Service won't stop quickly:** known. `pygame`'s import installs SDL2
  signal handlers that pre-empt Python's own — `systemctl stop` waits
  `TimeoutStopSec=3` and then SIGKILLs the renderer. The renderer holds
  no critical state, so this is harmless.

## Status

- Stage 1: dual-display driver + standalone smoke test ✓
- Stage 2: idle animation end-to-end ✓
- Stage 3: UDP protocol + all 8 states ✓
- Stage 4: systemd unit + install script ✓
- Pending: hardware wiring + on-device validation
