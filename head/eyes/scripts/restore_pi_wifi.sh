#!/usr/bin/env bash
# Copy the Jetson's wifi profile onto a freshly inserted homeeyes Pi SD
# card. Use after reflashing or whenever the Pi loses its wifi config.
#
# Usage:
#   ./restore_pi_wifi.sh                # auto-detect SD mount
#   ./restore_pi_wifi.sh /media/jcnash  # override mount parent
#
# Requires sudo (NetworkManager profiles are root-only).

set -euo pipefail

# --- locate the SD card's rootfs ---
search_root="${1:-/media/$USER}"
rootfs=""
for cand in "$search_root"/rootfs /mnt/rootfs /media/*/rootfs; do
    [ -d "$cand/etc/NetworkManager" ] || continue
    rootfs="$cand"
    break
done

if [ -z "$rootfs" ]; then
    echo "error: no Pi SD card found (looked for */rootfs with NetworkManager dir)" >&2
    echo "       insert the card and remount, or pass the mount parent as \$1" >&2
    exit 1
fi

# --- sanity check it's actually the eyes Pi ---
hostname_file="$rootfs/etc/hostname"
if [ ! -f "$hostname_file" ]; then
    echo "error: $rootfs doesn't look like a Pi rootfs (no /etc/hostname)" >&2
    exit 1
fi
pi_hostname="$(cat "$hostname_file")"
echo "found Pi SD at $rootfs (hostname: $pi_hostname)"
if [ "$pi_hostname" != "homeeyes" ]; then
    read -r -p "  hostname is '$pi_hostname', not 'homeeyes' — continue anyway? [y/N] " ans
    [ "$ans" = "y" ] || [ "$ans" = "Y" ] || { echo "aborted"; exit 1; }
fi

# --- find Jetson's wifi profiles ---
src_dir="/etc/NetworkManager/system-connections"
dst_dir="$rootfs/etc/NetworkManager/system-connections"

# Need sudo to read the source profiles.
mapfile -t wifi_files < <(
    sudo find "$src_dir" -maxdepth 1 -name "*.nmconnection" -print0 \
    | xargs -0 -I{} sudo grep -lE "^type=(wifi|802-11-wireless)$" {} 2>/dev/null
)

if [ ${#wifi_files[@]} -eq 0 ]; then
    echo "error: no wifi .nmconnection found under $src_dir on this Jetson" >&2
    exit 1
fi

echo "copying ${#wifi_files[@]} wifi profile(s):"
for f in "${wifi_files[@]}"; do
    echo "  $(basename "$f")"
done

# --- copy + fix perms ---
sudo mkdir -p "$dst_dir"
for f in "${wifi_files[@]}"; do
    sudo cp -f "$f" "$dst_dir/"
done
sudo chmod 600 "$dst_dir"/*.nmconnection
sudo chown root:root "$dst_dir"/*.nmconnection

echo
echo "done. installed on SD card:"
sudo ls -l "$dst_dir"
echo
echo "next: sync, eject, put card back in Pi, power on."
echo "      then: ping homeeyes.local"
