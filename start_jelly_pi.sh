#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"
mkdir -p logs

LLAMA_BIN="${LLAMA_SERVER_BIN:-${HOME}/llama.cpp/build/bin/llama-server}"
MODEL_PATH="${ROOT_DIR}/models/jelly-qwen2.5-1.5b-Q8_0.gguf"
PORT_LLM="${LLM_PORT:-8080}"
PORT_API="${API_PORT:-8000}"

if [[ ! -x "${LLAMA_BIN}" ]]; then
  echo "llama-server not found at ${LLAMA_BIN}. Run bash install_pi5.sh first (or set LLAMA_SERVER_BIN)."
  exit 1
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
export JELLY_STRICT_WAKE_WORD="${JELLY_STRICT_WAKE_WORD:-true}"
export JELLY_WAKE_WINDOW_SEC="${JELLY_WAKE_WINDOW_SEC:-20}"
echo "Starting Jelly NOVA API on http://0.0.0.0:${PORT_API} (Wake word: ${JELLY_STRICT_WAKE_WORD}, window: ${JELLY_WAKE_WINDOW_SEC}s)..."
exec uvicorn api.server:app --host 0.0.0.0 --port "${PORT_API}"
