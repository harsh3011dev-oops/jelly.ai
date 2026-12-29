#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"
mkdir -p logs

LLAMA_BIN="${LLAMA_SERVER_BIN:-${HOME}/llama.cpp/build/bin/llama-server}"
Q4_MODEL_PATH="${ROOT_DIR}/models/jelly-qwen2.5-1.5b-Q4_K_M.gguf"
Q8_MODEL_PATH="${ROOT_DIR}/models/jelly-qwen2.5-1.5b-Q8_0.gguf"
MODEL_PATH="${MODEL_PATH:-${Q4_MODEL_PATH}}"
PORT_LLM="${LLM_PORT:-8080}"
PORT_API="${API_PORT:-8000}"

# Auto-free ports 8000 / 8080 from any stale Jelly instance (prevents Errno 98: Address already in use)
if [[ -z "${INVOCATION_ID:-}" ]]; then
  if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet jelly.service 2>/dev/null; then
    echo "[CLEANUP] Stopping running jelly.service before manual start..."
    sudo -n systemctl stop jelly.service 2>/dev/null || true
  fi
fi
pkill -f "uvicorn api.server:app" 2>/dev/null || true
pkill -f "${LLAMA_BIN}" 2>/dev/null || true
if command -v fuser >/dev/null 2>&1; then
  fuser -k "${PORT_API}/tcp" 2>/dev/null || true
  fuser -k "${PORT_LLM}/tcp" 2>/dev/null || true
fi
sleep 1

if [[ ! -x "${LLAMA_BIN}" ]]; then
  echo "llama-server not found at ${LLAMA_BIN}. Run bash install_pi5.sh first (or set LLAMA_SERVER_BIN)."
  exit 1
fi

# Auto-switch from Q8_0 (1.6 GB) to Q4_K_M (941 MB) once Q4_K_M is present
if [[ "${MODEL_PATH}" == "${Q4_MODEL_PATH}" ]]; then
  if [[ -s "${Q4_MODEL_PATH}" ]]; then
    if [[ -f "${Q8_MODEL_PATH}" ]]; then
      echo "[Q4 SWITCH] Q4_K_M found (941 MB). Removing old Q8_0 model (1.6 GB)..."
      rm -f "${Q8_MODEL_PATH}"
    fi
  elif [[ -n "${SPARK_HOST:-}" ]]; then
    echo "[Q4 SWITCH] Copying Q4_K_M (941 MB) from ${SPARK_HOST}..."
    mkdir -p "${ROOT_DIR}/models"
    scp "${SPARK_HOST}:/home/piet/Documents/harsh/exports/final_v2_2/jelly-qwen2.5-1.5b-Q4_K_M.gguf" "${Q4_MODEL_PATH}"
    if [[ -s "${Q4_MODEL_PATH}" && -f "${Q8_MODEL_PATH}" ]]; then
      echo "[Q4 SWITCH] Removing old Q8_0 model (1.6 GB)..."
      rm -f "${Q8_MODEL_PATH}"
    fi
  elif [[ -s "${Q8_MODEL_PATH}" ]]; then
    echo "[WARN] Q4_K_M not copied yet (models/*.gguf is gitignored and >100 MB)."
    echo "[WARN] Copy it once from DGX Spark, then re-run bash start_jelly_pi.sh:"
    echo "  scp piet@<SPARK_IP>:/home/piet/Documents/harsh/exports/final_v2_2/jelly-qwen2.5-1.5b-Q4_K_M.gguf ${Q4_MODEL_PATH}"
    echo "[WARN] Temporarily falling back to existing Q8_0 so Jelly stays online."
    MODEL_PATH="${Q8_MODEL_PATH}"
  else
    echo "[ERROR] Missing ${Q4_MODEL_PATH}. Copy it from DGX Spark:"
    echo "  scp piet@<SPARK_IP>:/home/piet/Documents/harsh/exports/final_v2_2/jelly-qwen2.5-1.5b-Q4_K_M.gguf ${Q4_MODEL_PATH}"
    exit 1
  fi
fi

# One-time safe cleanup: drop any stale poisoned qa_memory entries if news_database.db exists
if [[ -f "${ROOT_DIR}/carrot.webtool/data/news_database.db" ]]; then
  python3 - "${ROOT_DIR}/carrot.webtool/data/news_database.db" <<'PY' || true
import sqlite3, sys
try:
    conn = sqlite3.connect(sys.argv[1], timeout=3.0)
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='qa_memory'").fetchone():
        conn.execute("DELETE FROM qa_memory WHERE answer LIKE '%â%' OR query_norm IN ('who is current president of india','what is today gold rate in india','who is the president of india','who is president of india','who is the prime minister of india','who is prime minister of india')")
        conn.commit()
    conn.close()
except Exception:
    pass
PY
fi

echo "Starting Jelly LLM server (${MODEL_PATH}) on 127.0.0.1:${PORT_LLM}..."
"${LLAMA_BIN}" -m "${MODEL_PATH}" --host 127.0.0.1 --port "${PORT_LLM}"   -c 4096 -np 1 -b 512 -ub 256 -t 4 -fa on -ctk q8_0 -ctv q8_0   > "${ROOT_DIR}/logs/llama_server.log" 2>&1 &
SRV_PID=$!
trap 'kill ${SRV_PID} 2>/dev/null || true; wait ${SRV_PID} 2>/dev/null || true' EXIT

for _ in $(seq 1 45); do
  if curl -sf "http://127.0.0.1:${PORT_LLM}/health" >/dev/null; then
    break
  fi
  sleep 1
done

source "${ROOT_DIR}/.venv/bin/activate"

# Ensure OpenCV is installed for live face-detection camera stream (Tailscale web dashboard only; never on TFT)
if ! python -c "import cv2" >/dev/null 2>&1; then
  echo "[CAMERA] Installing opencv-python-headless into .venv for live face detection..."
  pip install --quiet "opencv-python-headless>=4.9.0" || echo "[WARN] Could not install opencv-python-headless; camera stream will relay raw JPEGs."
fi

# Permanently register systemd boot autostart once (skip if already running inside systemd or INSTALL_AUTOSTART=0)
if [[ -z "${INVOCATION_ID:-}" && "${INSTALL_AUTOSTART:-1}" == "1" ]] && command -v systemctl >/dev/null 2>&1; then
  SERVICE_PATH="/etc/systemd/system/jelly.service"
  if [[ ! -f "${SERVICE_PATH}" ]]; then
    RUN_USER="${USER:-$(whoami)}"
    LOG_FILE="${ROOT_DIR}/logs/jelly_autostart.log"
    echo "[AUTOSTART] Installing boot service ${SERVICE_PATH} (runs automatically on every Pi reboot)..."
    if sudo -n tee "${SERVICE_PATH}" >/dev/null <<EOF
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
    then
      sudo -n systemctl daemon-reload || true
      sudo -n systemctl enable jelly.service || true
      echo "[AUTOSTART] Enabled jelly.service on boot (logs: ${LOG_FILE})."
    else
      echo "[AUTOSTART] Run 'bash setup_autostart_pi5.sh' once (needs sudo) to enable boot autostart."
    fi
  fi
fi

# Ensure Tailscale Funnel exposes port 8000 (live camera dashboard + ESP32 endpoints) if available
if [[ -z "${INVOCATION_ID:-}" && "${ENABLE_FUNNEL:-1}" == "1" ]] && command -v tailscale >/dev/null 2>&1; then
  bash "${ROOT_DIR}/tailscale_funnel.sh" >/dev/null 2>&1 || true
fi

cd "${ROOT_DIR}/carrot.webtool"
export LLM_BACKEND=llama_cpp
export LLM_BASE_URL="http://127.0.0.1:${PORT_LLM}/v1"
export TRANSLATION_LAYER_ENABLED=false
echo "Starting Jelly NOVA API on http://0.0.0.0:${PORT_API} (Tailscale dashboard: / | Camera: /v1/camera/stream | ESP32: POST /v1/chat & /v1/voice/stream)..."
exec uvicorn api.server:app --host 0.0.0.0 --port "${PORT_API}"
