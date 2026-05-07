#!/bin/bash
# Install the eyes renderer on the Pi: venv, deps, systemd unit.
# Run from the eyes/ directory:
#     bash scripts/install.sh
# Does NOT enable or start the service automatically — do that manually with
#     sudo systemctl enable --now eyes.service

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# Sanity: this only makes sense on the Pi.
if ! command -v raspi-config &>/dev/null; then
    echo "WARNING: raspi-config not found; this script targets Raspberry Pi OS." >&2
fi

# Apt deps. Done quietly; failures here are noisy enough on stderr.
sudo apt-get update -qq
sudo apt-get install -y -qq \
    python3-venv python3-dev \
    libsdl2-2.0-0 \
    liblgpio1 liblgpio-dev \
    swig

# venv
if [[ ! -d .venv ]]; then
    python3 -m venv .venv
fi
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -e .

# Make sure SPI is enabled in firmware (idempotent).
sudo raspi-config nonint do_spi 0

# Install the systemd unit. Replaces an existing one without enabling it.
sudo install -m 0644 -o root -g root \
    "$PROJECT_ROOT/systemd/eyes.service" \
    /etc/systemd/system/eyes.service
sudo systemctl daemon-reload

cat <<EOF

eyes installed at: $PROJECT_ROOT
venv:              $PROJECT_ROOT/.venv
systemd unit:      /etc/systemd/system/eyes.service (installed, NOT enabled)

To enable + start (does not auto-run on this install):
  sudo systemctl enable --now eyes.service

To check status / follow logs:
  systemctl status eyes.service
  journalctl -u eyes.service -f

To run manually for testing instead of as a service:
  cd $PROJECT_ROOT
  .venv/bin/python -m eyes              # full mode (SPI push + UDP listener)
  .venv/bin/python -m eyes --no-display # UDP-only, e.g. for logic checks
EOF
