#!/usr/bin/env bash
# Install the brain + daemon as *user* services on the Linux target.
#
#   deploy/install_user_units.sh [brain] [alias]
#
# Defaults: brain=qwen35-08b-emotion, alias=<brain>.
# The units are generated from deploy/systemd/*.service with this checkout's
# absolute path substituted, so a clone anywhere works without editing units.
#
# Why user units: the plan's safety rule is that the agent runs unprivileged.
# systemd user services need `loginctl enable-linger <user>` to start at boot
# without an active login session; the script offers it but does not enable it
# silently.
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "error: systemd user units target Linux; this machine is $(uname -s)" >&2
  exit 1
fi

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BRAIN="${1:-qwen35-08b-emotion}"
ALIAS="${2:-$BRAIN}"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

mkdir -p "$UNIT_DIR"

for unit in llama-brain companiond; do
  sed -e "s|__APP_DIR__|$APP_DIR|g" \
      -e "s|__BRAIN__|$BRAIN|g" \
      -e "s|__ALIAS__|$ALIAS|g" \
      "$APP_DIR/deploy/systemd/$unit.service" > "$UNIT_DIR/$unit.service"
  echo "installed $UNIT_DIR/$unit.service"
done

systemctl --user daemon-reload
systemctl --user enable --now llama-brain.service
systemctl --user enable --now companiond.service

echo
echo "brain + daemon enabled. status:"
systemctl --user --no-pager --lines=0 status llama-brain.service companiond.service || true
echo
echo "start at boot without a login session:  loginctl enable-linger $USER"
echo "health:  curl -s http://127.0.0.1:8090/health | python3 -m json.tool"
