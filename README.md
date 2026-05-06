# homebot

Tracked indoor robot. ROS 2 Humble on Jetson Orin Nano Super (JetPack 6).

See `CLAUDE.md` for full architecture, hardware list, and conventions.

## Layout

```
homebot/
├── CLAUDE.md            # architecture + conventions (read this first)
├── README.md
└── robot_ws/            # colcon workspace
    └── src/
        ├── drivetrain/  # Hiwonder I2C motor driver, cmd_vel→odom
        ├── perception/  # LIDAR, camera, IMU, bumpers, VLM
        ├── voice/       # wake word → STT → LLM → TTS
        └── behavior/    # top-level orchestrator
```

Each package is `ament_python`, ships a single stub node that logs and spins.

## Build

Run on the Jetson (or any ROS 2 Humble box). Source ROS first.

```bash
source /opt/ros/humble/setup.bash
cd ~/robot_ws            # symlink or clone of this repo's robot_ws/
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

## Run

Each package exposes one console script:

```bash
ros2 run drivetrain drivetrain_node
ros2 run perception perception_node
ros2 run voice      voice_node
ros2 run behavior   behavior_node
```

## Dev workflow

- Code on dev box, push, pull on Jetson, rebuild.
- `colcon build --symlink-install` — Python edits picked up without rebuild.
- Lint: `ruff check robot_ws/src` ; format: `black robot_ws/src`.

## Status

Skeleton only. Build sequence next: motor driver → LIDAR → SLAM → Nav2 → camera → VLM → audio → wake/STT → LLM → TTS → behavior. See `CLAUDE.md`.
