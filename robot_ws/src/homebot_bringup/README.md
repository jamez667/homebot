# homebot_bringup

Top-level launch + systemd + udev for the whole stack. Brings up
everything currently wired and tested live; head/body subsystems are
opt-in toggles for when their parts arrive.

## One-shot launch

```bash
cd ~/Projects/Personal/homebot/robot_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch homebot_bringup homebot.launch.py
```

Toggles (each `true`/`false`):

| Arg     | Default | What it runs                                                    |
|---------|---------|-----------------------------------------------------------------|
| `lidar` | true    | `sllidar_ros2` (RPLIDAR C1) → `/scan`                           |
| `camera`| true    | `usb_cam` (InnoMaker) → `/image_raw[/compressed]`               |
| `voice` | true    | LLM + TTS + STT + `audio_output_node`                           |
| `mcp`   | true    | MCP server on `0.0.0.0:8765`                                    |
| `head`  | false   | `head_node servo_node` (Waveshare bus servo)                    |
| `body`  | false   | `body_node serial_bridge_node` (Pico bumpers/current/grabber)   |

Examples:

```bash
# everything that's wired today
ros2 launch homebot_bringup homebot.launch.py

# without lidar (e.g. unplugged for debug)
ros2 launch homebot_bringup homebot.launch.py lidar:=false

# once parts are in
ros2 launch homebot_bringup homebot.launch.py head:=true body:=true
```

## Stable device names (udev)

Install once:

```bash
sudo cp install/homebot_bringup/share/homebot_bringup/udev/99-homebot.rules /etc/udev/rules.d/
sudo udevadm control --reload && sudo udevadm trigger
```

Then:

| Device                | Symlink              |
|-----------------------|----------------------|
| Pi Pico (body MCU)    | `/dev/homebot_pico`  |
| RPLIDAR C1            | `/dev/rplidar`       (perception/udev/99-rplidar.rules) |
| Waveshare bus servo   | `/dev/homebot_head_bus` (uncomment + add serial in 99-homebot.rules once plugged in) |

The Waveshare adapter is also CP210x, so it'll fight the lidar for `/dev/rplidar` until you tighten `99-rplidar.rules` to match the lidar's serial number too. See the comment at the top of `99-homebot.rules`.

## Auto-start at boot (systemd)

Install the unit file once:

```bash
sudo cp install/homebot_bringup/share/homebot_bringup/systemd/homebot.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now homebot.service
```

Status / logs:

```bash
systemctl status homebot.service
journalctl -u homebot.service -f
```

The unit reads `~/.config/homebot/env` for `GEMINI_API_KEY` (and any future secrets), so make sure that file exists and has mode 600 before enabling.

## Stop / restart

```bash
sudo systemctl stop homebot.service        # SIGTERM, then SIGKILL after 5s
sudo systemctl restart homebot.service
```

The 5-second SIGKILL is the same pygame/SDL2 hijack we already document
in the eyes README — we accept the SIGKILL fallback since none of the
nodes have critical state to clean up.
