# Robot Project — CLAUDE.md

## Project overview
Tracked indoor robot for house mapping, navigation, voice interaction, and (future) toy-pushing. Runs ROS 2 Humble on a Jetson Orin Nano Super (JetPack 6).

## Hardware
- **Compute:** Jetson Orin Nano Super 8GB, Ubuntu 22.04, JetPack 6.x
- **Storage:** 256GB NVMe (boot drive)
- **Drivetrain:** Hiwonder tracked chassis, 2× DC encoder motors, Hiwonder 4-channel I2C motor driver
- **LIDAR:** Slamtec RPLIDAR C1 (USB)
- **Camera:** InnoMaker 1080P USB UVC webcam (130° FOV)
- **Microphone:** ReSpeaker Mic Array v2.0 (USB, XMOS XVF-3000 with onboard DOA/AEC/beamforming)
- **Audio out:** MAX98357A I2S amp → 4Ω 3W speaker (via Jetson 40-pin I2S)
- **IMU:** BNO085 (I2C, with onboard sensor fusion)
- **Current sensor:** Pololu ACS724 (analog, read via ADS1115 I2C ADC)
- **Bumpers:** 4× microswitches on Jetson GPIO
- **Battery:** 2× Zeee 3S 5200mAh LiPo in parallel (11.1V, 10400mAh total)

## Software stack
- **OS:** Ubuntu 22.04 on Jetson
- **Middleware:** ROS 2 Humble
- **SLAM:** slam_toolbox
- **Navigation:** Nav2
- **STT:** whisper.cpp or faster-whisper
- **LLM (local):** Ollama running Qwen 2.5 3B (or similar small model)
- **TTS:** Kokoro (via kokoro-onnx)
- **Wake word:** openWakeWord (CPU-based, always-on)

## Architecture principles
- ROS 2 nodes for hardware abstraction (motor, lidar, camera, audio)
- Voice pipeline runs as a Python service that talks to ROS 2 over a topic/action interface
- The behavior layer (what to do when) is the highest-level node, calls into navigation and voice services
- All long-running models load once at startup, not per request
- Aggressive idle management — the Jetson should drop to low power when nothing's happening

## Code conventions
- Python 3.10+ for high-level nodes
- C++ only when latency matters (rare for this project)
- Type hints on all Python function signatures
- Black formatting, ruff linting
- One ROS 2 package per major subsystem (drivetrain, perception, voice, behavior)
- License field in `package.xml` / `setup.py`: `Proprietary`

## Workspace layout
Repo root *is* the project. Colcon workspace lives at `robot_ws/` inside the repo. On the Jetson, either clone the repo directly to `~/robot_ws`, or symlink `~/robot_ws -> <repo>/robot_ws`.

```
homebot/
├── CLAUDE.md
├── README.md
├── .gitignore
└── robot_ws/
    └── src/
        ├── drivetrain/   # ament_python — Hiwonder I2C, cmd_vel→odom
        ├── perception/   # ament_python — LIDAR, camera, IMU, bumpers, VLM
        ├── voice/        # ament_python — wake → STT → LLM → TTS
        └── behavior/     # ament_python — top-level orchestrator
```

Each package ships a single console_script entry point named `<pkg>_node`, runnable via `ros2 run <pkg> <pkg>_node`. Stubs currently log "started" and spin.

## Build sequence (planned)
1. ✅ Workspace skeleton, 4 empty packages
2. Hiwonder motor driver (I2C, /cmd_vel → /odom)
3. RPLIDAR C1 node (wrap rplidar_ros)
4. slam_toolbox bring-up + manual mapping test
5. Nav2 config
6. USB camera node
7. VLM "what do you see"
8. ReSpeaker capture node
9. Wake word + faster-whisper STT
10. Ollama LLM service node
11. Kokoro TTS node
12. Behavior node tying it all together
13. **TODO:** MCP server exposing robot capabilities as tools (`say`, `set_state`, `drive`, `look_around`, ...) so I can issue natural-language commands remotely from Claude Desktop or any MCP client. Wraps the existing voice/eyes/drivetrain ROS topics; runs on the Jetson; reachable over the home wifi.
14. Later: IMU fusion, bumpers, current monitoring, idle power management

## Tooling notes for Claude
- Check `jetson-containers` (https://github.com/dusty-nv/jetson-containers) before building Whisper/Ollama/llama.cpp from source — prebuilt images for JetPack 6 save hours.
- Don't suggest Raspberry Pi code, drivers, or device trees. This is Jetson Orin Nano + JetPack 6.
- Ask before installing system packages or modifying device tree / boot config.
- Commit-sized changes only. No drive-by refactors.

## What I want from you (Claude)
- Always check existing code before writing new code
- If I ask for something that conflicts with another part of the system, flag it
- Don't write code that runs on Raspberry Pi unless explicitly asked — this is Jetson Orin Nano, JetPack 6
- Ask before installing system packages or modifying device tree
- When in doubt about hardware specs, ask me to check the datasheet rather than guessing