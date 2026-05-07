# body/pico

MicroPython firmware for the Raspberry Pi Pico, the body MCU. The head's
STS3215 servos are driven directly from the Jetson via a Waveshare
USB-to-bus adapter; this Pico handles everything else on the chassis.

```
                           +------ Jetson Orin Nano ------+
                           |                              |
                           |  ROS, MCP, voice stack       |
                           |                              |
                           +--^------------^-------+------+
                              |USB serial   |USB serial    |USB
                              |             |              |
              +---------------+---+   +-----+----------+   +---+
              |   Waveshare bus   |   |   Pico (this)  |   |...|
              |   adapter (head)  |   +-----+----------+
              +-----+-------------+         |
                    |                       +--- 4x bumper switches (GPIO)
                    +--- STS3215 (pan, tilt) +-- ACS724 -> ADS1115 (I2C)
                                             +-- toy grabber servo (PWM)
```

## Wiring (defaults; constants at top of `main.py`)

| Function       | Pin(s)             | Notes                              |
|----------------|--------------------|------------------------------------|
| Bumper 1..4    | GPIO 6, 7, 8, 9    | Active-low, internal pull-up       |
| Grabber servo  | GPIO 10            | 50 Hz, 1.0–2.0 ms pulse            |
| ADS1115 SDA    | GPIO 4             | I2C0                               |
| ADS1115 SCL    | GPIO 5             | I2C0                               |
| Onboard LED    | GPIO 25            | Heartbeat — solid on after `main`  |

ACS724 wiring: powered from 5 V, output → ADS1115 AIN0, common ground.
The grabber servo wants its own 5 V rail (NOT the Pico's USB 5 V) under
load — even SG90s pull >0.5 A peak.

## Wire protocol (newline-delimited JSON over `/dev/ttyACM0`)

**Requests** (Jetson → Pico):
```
{"cmd":"ping"}
{"cmd":"grab", "angle": 30}            // 0..180 deg
{"cmd":"calibrate_current"}            // tare zero offset
```

**Replies** to a request: one JSON object on its own line:
```
{"ok": true, "pong": true}
{"ok": true, "angle": 30}
{"ok": true, "zero_v": 2.504}
{"ok": false, "error": "..."}
```

**Streaming events** (Pico → Jetson, asynchronous):
```
{"event": "ready", ...}
{"event": "bumper", "id": 2, "state": "pressed"}
{"event": "bumper", "id": 2, "state": "released"}
{"event": "current", "amps": 0.842}    // ~10 Hz
```

Downstream parsers should accept either shape per line; replies and
events are interleaved.

## Flashing

```bash
cd body/pico
mpremote cp main.py :main.py
mpremote reset
```

## Smoke test from the Jetson

```bash
# events stream + reply to a single ping
python3 - <<'PY'
import serial, time, json
s = serial.Serial("/dev/ttyACM0", 115200, timeout=2)
time.sleep(1.2)
while s.in_waiting:
    print("rx:", s.readline().decode().rstrip())
s.write(b'{"cmd":"ping"}\n')
print("ping reply:", s.readline().decode().rstrip())
PY
```

## Calibrating the current sensor

The ACS724's idle output drifts slightly per board / supply rail. Run
`{"cmd":"calibrate_current"}` while the robot is **idle (no current
draw)** to capture the true zero offset.

## Soft caveats / future work

- Bumper polling at 100 Hz with 30 ms debounce. Plenty for microswitches.
- ADS1115 is in single-shot mode at 128 SPS; current samples emitted
  ~10 Hz. Bump `CURRENT_SAMPLE_HZ` for higher rate.
- Grabber pulse range is the SG90/MG90S default 1–2 ms. For wider servos
  (e.g. MG996R that wants 0.5–2.5 ms), edit `GRABBER_PULSE_*_NS`.
- No persistent calibration: `calibrate_current` only updates RAM. Add a
  flash-stored offset later if useful.
