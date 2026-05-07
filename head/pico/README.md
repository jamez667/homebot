# head/pico

MicroPython firmware for the Raspberry Pi Pico that drives the head's
pan + tilt via 2x Feetech STS3215 smart servos. The Pico is a small
servo-bus controller; the Jetson talks to it over USB serial with
newline-delimited JSON.

```
Jetson  --USB--  Pico (this firmware)  --half-duplex TTL UART--  STS3215 (pan, ID=1)
                                                                  STS3215 (tilt, ID=2)
                            |
                       6-7.4 V external
```

## Wiring (defaults; constants at top of main.py)

| Pico pin | What            | Notes                                             |
|----------|-----------------|---------------------------------------------------|
| GPIO 0   | UART0 TX        | -> half-duplex buffer input                       |
| GPIO 1   | UART0 RX        | <- buffer output (taps the bus for future reads)  |
| GPIO 2   | Direction / OE  | HIGH = transmit, LOW = listen. Set DIR_PIN=None if your buffer board self-arbitrates. |
| GPIO 25  | Onboard LED     | Heartbeat — solid on once `main` reaches the loop.|
| GND      | Ground          | Common with servo bus + power supply.             |

Servos:
- **Power: 6.0–7.4 V external supply, NOT from the Pico.** STS3215 stall current is ~1.5 A — well over what USB delivers.
- **Common ground** with the Pico.
- **Bus is daisy-chained.** Both servos share the data line; differentiated by ID.

## Servo ID assignment (one-time)

Every STS3215 ships with ID=1. You need ID=1 (pan) and ID=2 (tilt) on
the same bus. Plug **one servo at a time** and run:

```
echo '{"cmd":"set_id","from":1,"to":2}' > /dev/ttyACM0
```

Then power-cycle that servo and connect both to the bus. Verify with
`{"cmd":"ping"}` from each ID (extend the firmware to ping a specific
ID once the read path is wired).

## Wire protocol

Newline-delimited JSON, both directions, on `/dev/ttyACM0`.

```
{"cmd":"ping"}
{"cmd":"pan_tilt", "pan": 30, "tilt": -10}     # degrees, optional "speed": 0..2400
{"cmd":"raw", "id": 1, "position": 2048}       # raw 0..4095 ticks
{"cmd":"set_id", "from": 1, "to": 2}
```

Replies: one JSON object per line, `{"ok": true, ...}` on success or
`{"ok": false, "error": "..."}` on failure. The firmware also emits one
`{"event": "ready"}` line on boot.

## Flashing the firmware

```bash
# from this directory on the Jetson:
mpremote cp main.py :main.py
mpremote reset
```

The Pico runs `main.py` automatically on power-up. To recover a soft-
bricked board (infinite loop in main.py blocking REPL): hold BOOTSEL,
plug in, and reflash via `mpremote`.

## Smoke test from the Jetson

After flashing:

```bash
# 1) tag yourself into dialout if you haven't:
sudo usermod -aG dialout "$USER"
newgrp dialout

# 2) stream the boot banner + try a ping:
mpremote
>>> # Ctrl-D to soft reset the board, then
>>> # Ctrl-X to exit mpremote

# or directly:
echo '{"cmd":"ping"}' > /dev/ttyACM0
cat -v /dev/ttyACM0     # in another terminal, watch replies
```

## Limits and v0 caveats

- **Write-only**: this firmware sends commands but doesn't currently
  read responses from the bus, so it can't confirm a position was
  reached or detect an offline servo. Read support is straightforward
  to add (`uart.read()` after the TX turnaround) but not in v0.
- **No multi-byte SYNC_WRITE**: pan and tilt are written sequentially.
  For typical pan/tilt update rates this is fine; if we ever need
  perfectly synchronised motion, add the SYNC_WRITE (instruction
  0x83) path.
- **Soft limits hard-coded**: pan ±90°, tilt ±60°. Adjust the
  `PAN_LIMIT_DEG` / `TILT_LIMIT_DEG` constants if your mechanical
  range differs.
