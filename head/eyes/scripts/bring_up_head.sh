#!/usr/bin/env bash
# End-to-end head-Pi bring-up after a reflash. Orchestrates everything
# from a freshly Imager-flashed SD card to a working /dev/homebot_eyes.
#
# Run on the Jetson, with the freshly flashed SD card plugged into the
# Jetson's card reader (Imager's auto-mount).
#
# What it does, in order:
#   1. Patches the SD card: USB-gadget serial kernel args + wifi profile.
#   2. Installs the Jetson udev rule for /dev/homebot_eyes.
#   3. Tells you to eject + boot the Pi, then waits.
#   4. After the Pi joins wifi, rsyncs the eyes project over.
#   5. SSHes in and runs install.sh + enables eyes.service.
#   6. Reboots the Pi (gadget kernel args need a clean boot).
#   7. Waits for /dev/homebot_eyes to appear over USB.
#   8. Restarts homebot.service so voice_node opens the new device.
#
# Idempotent at every stage. Safe to re-run.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PI_HOST="${PI_HOST:-homeeyes.local}"
PI_USER="${PI_USER:-jcnash}"
EYE_DEVICE="${EYE_DEVICE:-/dev/homebot_eyes}"
UDEV_RULE="$REPO_ROOT/robot_ws/src/homebot_bringup/udev/99-homebot.rules"

say() { printf "\n=== %s ===\n" "$*"; }
prompt() { read -r -p "$* [enter to continue, Ctrl-C to abort] " _; }

# ---------- 1. patch SD card ----------
say "1/8  patching SD card (kernel gadget args + wifi profile)"
"$SCRIPT_DIR/prepare_fresh_sd.sh"

# ---------- 2. install udev rule on Jetson ----------
say "2/8  installing Jetson udev rule for $EYE_DEVICE"
if [ ! -f "$UDEV_RULE" ]; then
    echo "error: udev rule source missing: $UDEV_RULE" >&2
    exit 1
fi
sudo cp "$UDEV_RULE" /etc/udev/rules.d/
sudo udevadm control --reload
sudo udevadm trigger

# ---------- 3. wait for human to swap cards ----------
say "3/8  eject card + boot the Pi"
echo "  - safely eject the SD card from the Jetson"
echo "  - insert it in the Pi"
echo "  - apply power (USB cable to Pi's PWR IN or USB port)"
echo "  - wait for the green ACT LED to settle into its heartbeat blink"
prompt "ready?"

# ---------- 4. wait for Pi on wifi ----------
say "4/8  waiting for Pi to join wifi ($PI_HOST)"
for i in $(seq 1 60); do
    if ping -c 1 -W 1 "$PI_HOST" >/dev/null 2>&1; then
        echo "  Pi is up: $(getent hosts "$PI_HOST" | awk '{print $1}')"
        break
    fi
    [ "$i" -eq 60 ] && { echo "timeout waiting for $PI_HOST after 60s" >&2; exit 1; }
    sleep 1
done

# ---------- 5. rsync eyes project ----------
say "5/8  rsync'ing $REPO_ROOT to Pi:~/homebot/"
rsync -aq --exclude .venv --exclude __pycache__ --exclude .git \
    "$REPO_ROOT/" "$PI_USER@$PI_HOST:~/homebot/"

# ---------- 6. install + enable eyes.service ----------
say "6/8  installing eyes.service on Pi"
ssh "$PI_USER@$PI_HOST" \
    'cd ~/homebot/head/eyes && bash scripts/install.sh && sudo systemctl enable eyes.service'

# ---------- 7. reboot Pi so g_serial loads cleanly ----------
say "7/8  rebooting Pi (gadget kernel args + pwm overlay need a clean boot)"
ssh "$PI_USER@$PI_HOST" 'sudo systemctl reboot' || true
sleep 5

# Wait for the USB CDC ACM device to appear on the Jetson.
echo "  waiting for $EYE_DEVICE to appear..."
for i in $(seq 1 90); do
    if [ -e "$EYE_DEVICE" ]; then
        echo "  $EYE_DEVICE is up: $(readlink -f "$EYE_DEVICE")"
        break
    fi
    [ "$i" -eq 90 ] && { echo "timeout waiting for $EYE_DEVICE after 90s" >&2; exit 1; }
    sleep 1
done

# ---------- 8. restart homebot.service ----------
say "8/8  restarting homebot.service so voice_node picks up the new device"
sudo systemctl restart homebot.service
sleep 2
systemctl is-active homebot.service

echo
echo "done. say 'jarvis' and watch the eyes change color."
