# homebot

Tracked indoor robot (ROS 2 Humble on a Jetson Orin Nano Super, JetPack 6) for house mapping, navigation, voice interaction, and remote MCP control.

## Hardware

- Compute: Jetson Orin Nano Super 8GB, Ubuntu 22.04, JetPack 6.x, 256GB NVMe boot drive
- Drivetrain: Hiwonder tracked chassis, 2x DC encoder motors, Hiwonder 4-channel I2C motor driver
- LIDAR: Slamtec RPLIDAR C1 (USB)
- Camera: InnoMaker 1080P USB UVC webcam (130 deg FOV)
- Mic: ReSpeaker Mic Array v2.0 (USB, XMOS XVF-3000, onboard DOA/AEC/beamforming)
- Audio out: MAX98357A I2S amp -> 4ohm 3W speaker (Jetson 40-pin I2S)
- IMU: BNO085 (I2C, onboard sensor fusion)
- Current sensor: Pololu ACS724 (analog, via ADS1115 I2C ADC)
- Bumpers: 4x microswitches on Jetson GPIO
- Battery: 2x Zeee 3S 5200mAh LiPo in parallel (11.1V, 10400mAh total)
- Body: serial-connected Pi Pico handles bumpers, current sensor, grabber servo (`body_node`)
- Head: STS3215 pan/tilt servos via a Waveshare USB-to-bus adapter (`head_node`)

## Packages (`robot_ws/src/`)

| Package | Purpose |
|---|---|
| `drivetrain` | Hiwonder I2C motor controller: `/cmd_vel` in, `/odom` out |
| `perception` | RPLIDAR C1, USB camera, IMU, bumpers, plus VLM scene description |
| `voice` | ReSpeaker capture -> openWakeWord -> Parakeet STT (ONNX) -> Ollama/Gemini LLM -> Kokoro TTS |
| `behavior` | Top-level orchestrator: Nav2, voice, perception, idle power management |
| `body_node` | Serial bridge to the body Pi Pico |
| `head_node` | Drives head pan/tilt servos |
| `homebot_bringup` | Top-level launch + systemd + udev for the whole stack |
| `memory` | Persistent memory: SQLite facts table (always-injected) + sqlite-vec episode embeddings; surprise-memory extractor |
| `mcp_server` | Streamable-HTTP MCP server (`0.0.0.0:8765`) exposing `chat`, `eye_state`, `eye_look`, `eye_blink`, `eye_color`, `ask`, `say`, `drive`, `health` to remote MCP clients |

`mcp_server`'s `chat()` is the natural-language entry point: an always-loaded local Qwen 2.5 3B picks a tool call via Ollama native tool-calling, dispatches simple tools itself, and escalates hard requests to Gemini (`provider=online`) with local fallback on cloud failure. See `robot_ws/src/mcp_server/README.md` for the full cascade.

## Commands

```bash
source /opt/ros/humble/setup.bash
cd robot_ws              # or ~/robot_ws symlink/clone on the Jetson
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash

ros2 run <pkg> <pkg>_node   # e.g. ros2 run drivetrain drivetrain_node

ruff check robot_ws/src    # lint
black robot_ws/src         # format
```

Python edits are picked up without a rebuild once sourced (`colcon build --symlink-install`).

## Conventions

- Python 3.10+ for high-level nodes; C++ only when latency actually matters (rare here)
- Type hints on all Python function signatures
- One ROS 2 package per subsystem; each ships a single `console_script` entry point named `<pkg>_node`
- `license` field in every `package.xml`/`setup.py`: `Proprietary`
- Long-running models (STT/LLM/TTS) load once at startup, never per request
- Aggressive idle power management — the Jetson should drop to low power when nothing's happening

## Gotchas

- This is Jetson Orin Nano + JetPack 6 — never suggest Raspberry Pi code, drivers, or device trees
- Check [jetson-containers](https://github.com/dusty-nv/jetson-containers) before building Whisper/Ollama/llama.cpp from source — prebuilt images for JetPack 6 save hours
- Ask before installing system packages or modifying device tree / boot config
- Commit-sized changes only, no drive-by refactors
- Ask to check the datasheet rather than guessing on hardware specs

## Status

Beyond the original 4-package skeleton: `body_node`, `head_node`, `homebot_bringup`, `memory`, and `mcp_server` all exist and work. Still open: SLAM/Nav2 bring-up, full voice pipeline wiring, IMU fusion.

## Specs
- `docs/specs/` describes how the system is meant to work, and why. It is not a ticket list: a reader who has never seen the code should be able to predict the code from the spec.
- One file per subsystem, `NN-slug.md` (next free `NN`). Shape: `# NN — Title`, the status lines, `## Principle` (the one commitment the spec protects), then structure, then consequences. Name the paths/modules it governs.
- Every spec starts, under its title, with:
  ```
  Status: Planned | Partial | Done — what's built; what isn't yet
  Updated: YYYY-MM-DD
  ```
  For `Partial`, name the sections or items not built yet (e.g. `Partial — §1–3 built; §4 sync and §5 export not started`).
- Change the spec in the same commit as the code it governs, and update `Status` and `Updated`. A new subsystem needs a spec. When code and spec disagree, fix one of them; don't leave them apart.
- A spec over 40,000 characters splits into `docs/specs/<name>/NN-<slug>.md`, one file per `##` section, with `<name>.md` kept as an index linking each section. Move the text; don't rewrite it.

## File size
- Source files over 500 lines: consider splitting. Over 1000 lines: split before adding more. Lockfiles, generated and vendored code are exempt.

## Duplication
- Before writing a new function or type, search this repo (and sibling crates/packages) for one that already does the job; reuse or extend it.
- Before committing 40+ added lines, take a distinctive 3-word phrase from each new function/type, search the workspace for it, and merge any duplicate you find instead of shipping both.

## Keeping this file current
- When you're corrected about how this repo works, or hit a non-obvious gotcha, add a terse bullet here (or to the nearest nested AGENTS.md) in the same change.

## Git
- Solo project: commit straight to `main`, no feature branches.
