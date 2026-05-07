"""homebot body: Raspberry Pi Pico firmware (MicroPython 1.19+).

Body MCU. The head's STS3215 servos are now driven directly from the
Jetson via a Waveshare USB-to-bus adapter, so this Pico no longer
talks to smart servos. New duties:

  - 4 bumper microswitches (active-low, debounced, edge-triggered events)
  - ACS724 hall-effect current sensor read via ADS1115 over I2C
  - 1 hobby PWM servo for the toy grabber

Wire protocol on USB serial (newline-delimited JSON, both directions):

    request:   {"cmd":"ping"}
               {"cmd":"grab", "angle": <0..180>}
               {"cmd":"calibrate_current"}     # zero-offset at idle
    events:    {"event":"ready", ...}
               {"event":"bumper", "id": <1..4>, "state": "pressed"|"released"}
               {"event":"current", "amps": <float>}     # ~10 Hz

Reply to a request: a single JSON object with "ok": bool. Streamed
events arrive asynchronously interleaved with replies; downstream
parsers must accept both shapes per line.

Pin map (override at the top of this file):
    Bumpers 1..4   GPIO  6, 7, 8, 9   active-low, internal pull-up
    Grabber PWM    GPIO 10            50 Hz, 1.0-2.0 ms pulse
    ADS1115 I2C0   SDA GPIO 4, SCL GPIO 5  (address 0x48, AIN0)
"""

import json
import select
import struct
import sys
import time

from machine import I2C, PWM, Pin

# --- configuration ---------------------------------------------------------

BUMPER_PINS = (6, 7, 8, 9)  # 4 microswitches; index 0 -> bumper id 1
GRABBER_PIN = 10
GRABBER_FREQ_HZ = 50
GRABBER_PULSE_MIN_NS = 1_000_000  # 1 ms == servo angle 0
GRABBER_PULSE_MAX_NS = 2_000_000  # 2 ms == servo angle 180

I2C_ID = 0
I2C_SDA_PIN = 4
I2C_SCL_PIN = 5
I2C_FREQ = 100_000
ADS1115_ADDR = 0x48

# ACS724 sensitivity in V/A. Set to match the variant you bought:
#   5A  -> 0.400  V/A
#   10A -> 0.200  V/A     (good fit for this robot at 11.1V * a few amps)
#   20A -> 0.100  V/A
#   30A -> 0.066  V/A
ACS724_SENSITIVITY_V_PER_A = 0.200
ACS724_NOMINAL_VCC = 5.0  # ACS724 powered from 5 V; idle output = VCC/2

CURRENT_SAMPLE_HZ = 10
BUMPER_POLL_HZ = 100
DEBOUNCE_MS = 30

# --- I/O setup -------------------------------------------------------------

led = Pin(25, Pin.OUT)
led.value(0)

bumper_inputs = [Pin(p, Pin.IN, Pin.PULL_UP) for p in BUMPER_PINS]
bumper_state = [pin.value() for pin in bumper_inputs]  # 1=released, 0=pressed
bumper_last_change_ms = [0] * len(bumper_inputs)

grabber_pwm = PWM(Pin(GRABBER_PIN))
grabber_pwm.freq(GRABBER_FREQ_HZ)
grabber_pwm.duty_u16(0)  # idle, no pulse, until first command

i2c = I2C(I2C_ID, sda=Pin(I2C_SDA_PIN), scl=Pin(I2C_SCL_PIN), freq=I2C_FREQ)


# --- ADS1115 minimal driver ------------------------------------------------
#
# Single-ended single-shot reads on AIN0 with PGA = +/-4.096 V (covers the
# ACS724's 0-5 V output range). 16-bit signed conversion register.

_ADS_REG_CONVERSION = 0x00
_ADS_REG_CONFIG = 0x01

# Config register fields:
#   OS=1 (begin single conversion)
#   MUX=100 (AIN0 vs GND)
#   PGA=001 (+/-4.096 V FS)
#   MODE=1 (single-shot)
#   DR=100 (128 SPS)
#   COMP_QUE=11 (disable comparator)
_ADS_PGA_FS_VOLTS = 4.096
_ADS_CONFIG_AIN0 = (
    (1 << 15) | (0b100 << 12) | (0b001 << 9) | (1 << 8) | (0b100 << 5) | 0b00011
)


def ads_read_volts():
    cfg = _ADS_CONFIG_AIN0
    i2c.writeto_mem(ADS1115_ADDR, _ADS_REG_CONFIG, struct.pack(">H", cfg))
    # 128 SPS -> ~7.8 ms per conversion. 10 ms is comfortable.
    time.sleep_ms(10)
    raw = i2c.readfrom_mem(ADS1115_ADDR, _ADS_REG_CONVERSION, 2)
    (val,) = struct.unpack(">h", raw)  # signed 16-bit
    return val * (_ADS_PGA_FS_VOLTS / 32768.0)


# --- ACS724 conversion -----------------------------------------------------

# Calibrated zero offset; updated by the calibrate_current command. Seed
# with the nominal VCC/2 so we report something sensible until calibrated.
_current_zero_v = ACS724_NOMINAL_VCC / 2.0


def read_current_amps():
    v = ads_read_volts()
    return (v - _current_zero_v) / ACS724_SENSITIVITY_V_PER_A


def calibrate_current_zero():
    global _current_zero_v
    s = 0.0
    n = 16
    for _ in range(n):
        s += ads_read_volts()
    _current_zero_v = s / n
    return _current_zero_v


# --- grabber servo ---------------------------------------------------------


def set_grabber_angle(angle_deg):
    angle = max(0.0, min(180.0, float(angle_deg)))
    pulse_ns = int(
        GRABBER_PULSE_MIN_NS
        + (GRABBER_PULSE_MAX_NS - GRABBER_PULSE_MIN_NS) * angle / 180.0
    )
    grabber_pwm.duty_ns(pulse_ns)
    return angle


# --- JSON command handlers -------------------------------------------------


def cmd_ping(_msg):
    return {"ok": True, "pong": True}


def cmd_grab(msg):
    angle = set_grabber_angle(msg.get("angle", 90.0))
    return {"ok": True, "angle": angle}


def cmd_calibrate_current(_msg):
    zero = calibrate_current_zero()
    return {"ok": True, "zero_v": zero}


DISPATCH = {
    "ping": cmd_ping,
    "grab": cmd_grab,
    "calibrate_current": cmd_calibrate_current,
}


# --- main loop -------------------------------------------------------------


def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")


def poll_bumpers(now_ms):
    for i, pin in enumerate(bumper_inputs):
        v = pin.value()
        if v == bumper_state[i]:
            continue
        if time.ticks_diff(now_ms, bumper_last_change_ms[i]) < DEBOUNCE_MS:
            continue
        bumper_last_change_ms[i] = now_ms
        bumper_state[i] = v
        emit(
            {
                "event": "bumper",
                "id": i + 1,
                "state": "released" if v else "pressed",
            }
        )


def main():
    led.value(1)
    emit(
        {
            "event": "ready",
            "bumpers": len(BUMPER_PINS),
            "current_sample_hz": CURRENT_SAMPLE_HZ,
            "ads1115_addr": ADS1115_ADDR,
        }
    )

    poller = select.poll()
    poller.register(sys.stdin, select.POLLIN)

    bumper_period_ms = 1000 // BUMPER_POLL_HZ
    current_period_ms = 1000 // CURRENT_SAMPLE_HZ
    last_bumper_ms = 0
    last_current_ms = 0

    while True:
        now_ms = time.ticks_ms()

        if time.ticks_diff(now_ms, last_bumper_ms) >= bumper_period_ms:
            poll_bumpers(now_ms)
            last_bumper_ms = now_ms

        if time.ticks_diff(now_ms, last_current_ms) >= current_period_ms:
            try:
                amps = read_current_amps()
                emit({"event": "current", "amps": round(amps, 3)})
            except Exception as e:
                emit({"event": "current_error", "error": str(e)})
            last_current_ms = now_ms

        # Short stdin poll so we keep ticking sensor schedules.
        if poller.poll(5):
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
