#!/usr/bin/env bash
# Install and verify PipeWire echo cancellation for the voice agent.
#
# Plan section 4.1: the AEC fix lives at the OS layer, not in the
# application. This copies 99-echo-cancel.conf into the user's
# PipeWire config drop-in, restarts the session services, and then checks
# that the aec_source / aec_sink nodes actually exist. The agent must
# capture aec_source and render to aec_sink; everything else keeps using
# the physical devices.
set -euo pipefail

fail() { echo "error: $*" >&2; exit 1; }

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "note: PipeWire AEC is a Linux-target stage (plan phase 1)."
  echo "      On this host the config was written for the target image only."
  echo "      Run this script on the custom Linux OS."
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONF_SRC="$ROOT/deploy/pipewire/99-echo-cancel.conf"
CONF_DIR="${AEC_CONF_DIR:-$HOME/.config/pipewire/pipewire.conf.d}"

[[ -f "$CONF_SRC" ]] || fail "config missing: $CONF_SRC"
command -v pw-cli >/dev/null 2>&1 || fail "pw-cli not found - is PipeWire installed?"
mkdir -p "$CONF_DIR"
cp "$CONF_SRC" "$CONF_DIR/99-echo-cancel.conf"
echo "installed: $CONF_DIR/99-echo-cancel.conf"

systemctl --user restart pipewire pipewire-pulse wireplumber 2>/dev/null \
  || systemctl --user restart pipewire 2>/dev/null \
  || echo "warn: could not restart the user session - restart pipewire manually"

sleep 1
if pw-cli ls Node 2>/dev/null | grep -q "aec_source"; then
  echo "ok: aec_source is live."
  pw-cli ls Node 2>/dev/null | grep -A2 "aec_sink" | head -6 || true
  echo
  echo "Point the agent at these nodes:"
  echo "  capture:  aec_source   (mic, echo-cancelled)"
  echo "  playback: aec_sink      (what the agent says)"
  echo
  echo "Then run the phase-1 gate:"
  echo "  python bench/loopback_aec.py --bank models/voice/bank --input-device aec_source"
else
  fail "aec_source did not appear - check journalctl --user -u pipewire"
fi
