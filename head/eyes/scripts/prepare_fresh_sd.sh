#!/usr/bin/env bash
# Apply the manual post-Imager edits a fresh Pi SD card needs for the
# homeeyes head: USB-gadget ethernet, plus copy the Jetson's wifi
# profile in case Imager's wifi setup gets skipped.
#
# Workflow:
#   1. Flash with Raspberry Pi Imager. Use EDIT SETTINGS to set:
#        - hostname:   homeeyes
#        - username:   jcnash
#        - SSH key:    /home/jcnash/.ssh/id_ed25519.pub
#        - wifi:       your home SSID/PSK
#   2. Leave the card in the Jetson (Imager auto-mounts bootfs+rootfs).
#   3. Run this script.
#   4. Eject card, put in Pi, power on.
#   5. ssh jcnash@homeeyes.local, then run head/eyes/scripts/install.sh.
#
# Idempotent — safe to re-run.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- locate the SD card's bootfs + rootfs ---
search_root="${1:-/media/$USER}"
bootfs=""
rootfs=""
for cand in "$search_root"/bootfs /mnt/bootfs /media/*/bootfs; do
    [ -f "$cand/cmdline.txt" ] || continue
    bootfs="$cand"
    rootfs="${cand%/bootfs}/rootfs"
    break
done

if [ -z "$bootfs" ] || [ ! -d "$rootfs" ]; then
    echo "error: no Pi SD card found (need both bootfs/ with cmdline.txt and rootfs/)" >&2
    echo "       insert the card and remount, or pass the mount parent as \$1" >&2
    exit 1
fi
echo "found Pi SD: $bootfs + $rootfs"

# --- 1. cmdline.txt: insert gadget-mode kernel args after 'rootwait' ---
# g_serial (CDC ACM) is the *eye command bus*: Jetson opens /dev/ttyACM*
# on its end, Pi sees /dev/ttyGS0. The module param `use_acm=1` is the
# difference between dumb tty-only and CDC ACM (control endpoints +
# host-recognizes-as-serial). DO NOT add a newline — cmdline.txt is one
# long line by spec.
# Also strip any legacy g_ether load, since g_ether and g_serial can't
# coexist on the same gadget endpoint.
cmdline="$bootfs/cmdline.txt"
if grep -q "g_serial.use_acm=1" "$cmdline"; then
    echo "  cmdline.txt: gadget serial args already present, skipping"
else
    echo "  cmdline.txt: removing any g_ether, inserting g_serial use_acm=1"
    sudo sed -i 's/,g_ether//g; s/g_ether,//g; s/g_ether//g' "$cmdline"
    sudo sed -i 's/\brootwait\b/rootwait modules-load=dwc2,g_serial g_serial.use_acm=1/' "$cmdline"
fi

# --- 2. config.txt: add dtoverlay=dwc2,dr_mode=peripheral under [all] ---
config="$bootfs/config.txt"
if grep -qE "^dtoverlay=dwc2,dr_mode=peripheral" "$config"; then
    echo "  config.txt: dwc2 peripheral overlay already present, skipping"
else
    echo "  config.txt: appending dwc2 peripheral overlay"
    sudo tee -a "$config" >/dev/null <<'EOF'

# USB ethernet gadget mode (homebot head — Pi <-> Jetson over USB)
[all]
dtoverlay=dwc2,dr_mode=peripheral
EOF
fi

# --- 3. wifi profile from this Jetson (Imager's setup CAN fail; this is belt+suspenders) ---
echo "  wifi profile: copying from Jetson"
"$SCRIPT_DIR/restore_pi_wifi.sh" "$search_root"

# --- 4. flush to disk so it's safe to eject ---
sync
echo
echo "ready. eject the card and put it in the Pi."
echo "after first boot: ssh jcnash@homeeyes.local"
echo "                  cd ~/homebot/head/eyes && bash scripts/install.sh"
