#!/usr/bin/env bash
set -euo pipefail

# Expose Jelly NOVA API (port 8000) over HTTPS via Tailscale Funnel for ESP32 & remote clients
PORT="${API_PORT:-8000}"
if ! command -v tailscale >/dev/null 2>&1; then
  echo "Tailscale not found. Install on Pi: curl -fsSL https://tailscale.com/install.sh | sh && sudo tailscale up"
  exit 1
fi

echo "Enabling Tailscale Funnel on http://127.0.0.1:${PORT}..."
sudo tailscale funnel --bg "${PORT}"
tailscale funnel status
echo "ESP32 can now POST JSON to: https://<your-pi-name>.<tailnet>.ts.net/v1/chat"
