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

# Enable the BCM2837 hardware-PWM channels on GPIO 12 (PWM0) and GPIO 13
# (PWM1) for the eye-tilt servos. Without this overlay /sys/class/pwm/pwmchip0
# is absent and the renderer falls back to no-op. Idempotent — only appends
# if no pwm-2chan line is already present (a prior install may have used a
# different pin pair; we don't second-guess the existing line).
BOOT_CONFIG=/boot/firmware/config.txt
PWM_OVERLAY='dtoverlay=pwm-2chan,pin=12,func=4,pin2=13,func2=4'
if ! grep -qE '^dtoverlay=pwm-2chan' "$BOOT_CONFIG"; then
    echo "Adding pwm-2chan dtoverlay to $BOOT_CONFIG (reboot required to take effect)."
    printf '\n# Hardware PWM for eye-tilt servos (eyes project)\n%s\n' "$PWM_OVERLAY" \
        | sudo tee -a "$BOOT_CONFIG" >/dev/null
    PWM_OVERLAY_ADDED=1
fi

# Disable analog audio. snd_bcm2835 (loaded by dtparam=audio=on) routes
# audio through the same hardware-PWM peripheral that pwm-2chan claims, and
# the audio driver wins silently — pwmchip0 appears writable but no signal
# reaches the pins. This Pi doesn't use analog audio (no jack; speaker is
# on the Jetson via I2S), so we comment the line out. Idempotent.
if grep -qE '^dtparam=audio=on' "$BOOT_CONFIG"; then
    echo "Disabling dtparam=audio=on in $BOOT_CONFIG (conflicts with pwm-2chan; reboot required)."
    sudo sed -i 's|^dtparam=audio=on|#dtparam=audio=on  # disabled: conflicts with pwm-2chan (eyes project)|' "$BOOT_CONFIG"
    AUDIO_DISABLED=1
fi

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
${PWM_OVERLAY_ADDED:+
*** REBOOT REQUIRED: pwm-2chan dtoverlay was added. Run "sudo reboot" before
    starting eyes.service so /sys/class/pwm/pwmchip0 becomes available. ***
}${AUDIO_DISABLED:+
*** REBOOT REQUIRED: dtparam=audio=on was disabled (conflicts with pwm-2chan).
    Run "sudo reboot" before starting eyes.service. ***
}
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
