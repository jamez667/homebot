"""homebot head: Raspberry Pi Pico firmware (MicroPython 1.19+).

Drives 2x Feetech STS3215 smart servos on a half-duplex TTL UART bus
(SCS / Dynamixel-V1-style protocol). Listens for newline-terminated JSON
commands on USB serial (sys.stdin) and emits JSON replies on stdout.

Wire protocol (request, one JSON object per line):
    {"cmd":"ping"}
    {"cmd":"pan_tilt", "pan":<deg>, "tilt":<deg>, "speed":<0-2400>?}
    {"cmd":"raw", "id":<n>, "position":<0-4095>, "speed":<0-2400>?}
    {"cmd":"set_id", "from":<old>, "to":<new>}

Reply: always one JSON object with "ok": bool, and either a normal
payload or {"error": "..."}.

Wiring (constants below, override per setup):
    UART0 TX  GPIO 0  -> bus data (through your half-duplex buffer)
    UART0 RX  GPIO 1  <- bus data (same line, for future read support)
    Direction GPIO 2  -> buffer DIR/OE pin. HIGH = transmit, LOW = listen.
                         Set DIR_PIN = None if your adapter handles
                         direction itself.
    Servo V+  = 6.0 - 7.4 V external supply (NOT from the Pico)
    Servo GND = common with Pico GND

ID assignment: out of the box every STS3215 is ID=1. Connect ONE servo
at a time and use the set_id command before bus-chaining.
"""

import json
import select
import sys
import time

from machine import Pin, UART

# --- configuration -------------------------------------------------------

UART_ID = 0
UART_TX_PIN = 0
UART_RX_PIN = 1
UART_BAUD = 1_000_000

DIR_PIN = 2  # None if not needed
DIR_TX_LEVEL = 1
DIR_RX_LEVEL = 0
TX_TURNAROUND_US = 100

PAN_ID = 1
TILT_ID = 2

# STS3215 typical full mechanical range is ~300 deg over 0..4095 counts.
# The pan/tilt limits are software safety stops, well inside that.
RANGE_DEG = 300.0
PAN_LIMIT_DEG = 90.0
TILT_LIMIT_DEG = 60.0
DEFAULT_SPEED = 1500  # 0..2400; lower = slower

# --- hardware setup ------------------------------------------------------

led = Pin(25, Pin.OUT)
led.value(0)

uart = UART(
    UART_ID,
    baudrate=UART_BAUD,
    tx=Pin(UART_TX_PIN),
    rx=Pin(UART_RX_PIN),
    timeout=10,
)

dir_pin = Pin(DIR_PIN, Pin.OUT) if DIR_PIN is not None else None
if dir_pin:
    dir_pin.value(DIR_RX_LEVEL)

# --- Feetech SCS protocol ------------------------------------------------

INST_PING = 0x01
INST_READ_DATA = 0x02
INST_WRITE_DATA = 0x03

REG_ID = 0x05
REG_GOAL_POSITION = 0x2A  # 2 bytes (L,H), followed by goal time + goal speed
REG_PRESENT_POSITION = 0x38

_HEADER = b"\xff\xff"


def _checksum(payload):
    return (~sum(payload)) & 0xFF


def _send_packet(servo_id, instruction, params=b""):
    """Send one SCS packet on the bus. Write-only for now."""
    payload = bytes([servo_id, len(params) + 2, instruction]) + bytes(params)
    chk = _checksum(payload)
    packet = _HEADER + payload + bytes([chk])

    if dir_pin:
        dir_pin.value(DIR_TX_LEVEL)
    uart.write(packet)

    # Wait for the bytes to clock out before flipping direction. 1 byte
    # at this baud is ~10 us, plus a small turnaround margin.
    settle_us = int(len(packet) * 10 * 1_000_000 / UART_BAUD) + TX_TURNAROUND_US
    time.sleep_us(settle_us)

    if dir_pin:
        dir_pin.value(DIR_RX_LEVEL)


def write_register(servo_id, address, data_bytes):
    _send_packet(
        servo_id, INST_WRITE_DATA, bytes([address]) + bytes(data_bytes)
    )


def write_goal_position(servo_id, position, speed=DEFAULT_SPEED):
    position = max(0, min(4095, int(position)))
    speed = max(0, min(2400, int(speed)))
    # Six bytes starting at REG_GOAL_POSITION:
    #   position (LSB, MSB), goal_time (LSB, MSB), goal_speed (LSB, MSB)
    data = bytes(
        [
            position & 0xFF,
            (position >> 8) & 0xFF,
            0,
            0,
            speed & 0xFF,
            (speed >> 8) & 0xFF,
        ]
    )
    write_register(servo_id, REG_GOAL_POSITION, data)


def angle_to_position(angle_deg, range_deg=RANGE_DEG):
    # 0 deg = 2048 (centre); range maps symmetrically to 0..4095.
    return int(2048 + (angle_deg / range_deg) * 4096.0)


# --- JSON command handlers ----------------------------------------------


def cmd_ping(_msg):
    return {"ok": True, "pong": True}


def cmd_pan_tilt(msg):
    pan = float(msg.get("pan", 0.0))
    tilt = float(msg.get("tilt", 0.0))
    speed = int(msg.get("speed", DEFAULT_SPEED))
    pan = max(-PAN_LIMIT_DEG, min(PAN_LIMIT_DEG, pan))
    tilt = max(-TILT_LIMIT_DEG, min(TILT_LIMIT_DEG, tilt))
    write_goal_position(PAN_ID, angle_to_position(pan), speed)
    write_goal_position(TILT_ID, angle_to_position(tilt), speed)
    return {"ok": True, "pan": pan, "tilt": tilt, "speed": speed}


def cmd_raw(msg):
    sid = int(msg["id"])
    pos = int(msg["position"])
    speed = int(msg.get("speed", DEFAULT_SPEED))
    write_goal_position(sid, pos, speed)
    return {"ok": True, "id": sid, "position": pos, "speed": speed}


def cmd_set_id(msg):
    """Reassign one servo's ID. Connect ONE servo at a time."""
    old_id = int(msg["from"])
    new_id = int(msg["to"])
    if not (0 <= new_id <= 253):
        return {"ok": False, "error": "new id out of range 0..253"}
    write_register(old_id, REG_ID, [new_id])
    return {
        "ok": True,
        "from": old_id,
        "to": new_id,
        "note": "power-cycle the servo if its ID didn't take",
    }


DISPATCH = {
    "ping": cmd_ping,
    "pan_tilt": cmd_pan_tilt,
    "raw": cmd_raw,
    "set_id": cmd_set_id,
}


# --- main loop ----------------------------------------------------------


def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")


def main():
    led.value(1)
    emit(
        {
            "event": "ready",
            "pan_id": PAN_ID,
            "tilt_id": TILT_ID,
            "uart_baud": UART_BAUD,
        }
    )

    poller = select.poll()
    poller.register(sys.stdin, select.POLLIN)

    while True:
        if not poller.poll(50):
            continue
        try:
            line = sys.stdin.readline()
        except Exception:
            continue
        if not line:
            continue
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as e:
            emit({"ok": False, "error": "invalid JSON: " + str(e)})
            continue
        if not isinstance(msg, dict) or "cmd" not in msg:
            emit({"ok": False, "error": "expected object with 'cmd'"})
            continue
        handler = DISPATCH.get(msg["cmd"])
        if handler is None:
            emit({"ok": False, "error": "unknown cmd: " + str(msg.get("cmd"))})
            continue
        try:
            emit(handler(msg))
        except Exception as e:
            emit({"ok": False, "error": "handler exception: " + repr(e)})


main()
