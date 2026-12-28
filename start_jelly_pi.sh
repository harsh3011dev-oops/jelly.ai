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
cd "${ROOT_DIR}/carrot.webtool"
export LLM_BACKEND=llama_cpp
export LLM_BASE_URL="http://127.0.0.1:${PORT_LLM}/v1"
export TRANSLATION_LAYER_ENABLED=false
echo "Starting Jelly NOVA API on http://0.0.0.0:${PORT_API} (ESP32 endpoint: POST /v1/chat & /v1/chat/stream)..."
exec uvicorn api.server:app --host 0.0.0.0 --port "${PORT_API}"
