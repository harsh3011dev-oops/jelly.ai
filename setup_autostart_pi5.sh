#!/usr/bin/env bash
set -euo pipefail

# Setup automatic boot startup for Jelly AI (llama-server + NOVA API + Face-Detection Camera Stream)
# Usage: bash setup_autostart_pi5.sh
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_NAME="jelly.service"
SERVICE_PATH="/etc/systemd/system/${SERVICE_NAME}"
RUN_USER="${USER:-$(whoami)}"
LOG_FILE="${ROOT_DIR}/logs/jelly_autostart.log"

mkdir -p "${ROOT_DIR}/logs"

echo "[1/3] Writing systemd unit ${SERVICE_PATH} (user=${RUN_USER})..."
sudo tee "${SERVICE_PATH}" >/dev/null <<EOF
[Unit]
Description=Jelly AI (llama-server Q4_K_M + NOVA API + Camera Face Detection)
After=network-online.target tailscaled.service sound.target
Wants=network-online.target

[Service]
Type=simple
User=${RUN_USER}
WorkingDirectory=${ROOT_DIR}
Environment=HOME=/home/${RUN_USER}
Environment=PYTHONUNBUFFERED=1
ExecStart=/usr/bin/env bash ${ROOT_DIR}/start_jelly_pi.sh
Restart=always
RestartSec=5
StandardOutput=append:${LOG_FILE}
StandardError=append:${LOG_FILE}
KillMode=control-group
TimeoutStopSec=15

[Install]
WantedBy=multi-user.target
EOF

echo "[2/3] Reloading systemd and enabling ${SERVICE_NAME} on boot..."
sudo systemctl daemon-reload
sudo systemctl enable --now "${SERVICE_NAME}"

echo "[3/3] Checking service status..."
sleep 2
sudo systemctl --no-pager --lines=12 status "${SERVICE_NAME}" || true

echo ""
echo "Done! Jelly will now AUTO-START every time Raspberry Pi 5 boots."
echo "  Live logs  : tail -f ${LOG_FILE}"
echo "  Restart    : sudo systemctl restart ${SERVICE_NAME}"
echo "  Stop       : sudo systemctl stop ${SERVICE_NAME}"
echo "  Disable    : sudo systemctl disable --now ${SERVICE_NAME}"
