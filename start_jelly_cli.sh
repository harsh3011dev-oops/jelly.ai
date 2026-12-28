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

if [[ "${MODEL_PATH}" == "${Q4_MODEL_PATH}" && -s "${Q4_MODEL_PATH}" && -f "${Q8_MODEL_PATH}" ]]; then
  echo "[Q4 SWITCH] Removing old Q8_0 model (1.6 GB) now that Q4_K_M (941 MB) is ready..."
  rm -f "${Q8_MODEL_PATH}"
elif [[ "${MODEL_PATH}" == "${Q4_MODEL_PATH}" && ! -s "${Q4_MODEL_PATH}" && -s "${Q8_MODEL_PATH}" ]]; then
  echo "[WARN] Q4_K_M missing; falling back to Q8_0 until copied from DGX Spark."
  MODEL_PATH="${Q8_MODEL_PATH}"
fi

"${LLAMA_BIN}" -m "${MODEL_PATH}" --host 127.0.0.1 --port "${PORT_LLM}"   -c 4096 -np 1 -b 512 -ub 256 -t 4 -fa on -ctk q8_0 -ctv q8_0   > "${ROOT_DIR}/logs/llama_server_cli.log" 2>&1 &
SRV_PID=$!
trap 'kill ${SRV_PID} 2>/dev/null || true; wait ${SRV_PID} 2>/dev/null || true' EXIT

for _ in $(seq 1 45); do
  if curl -sf "http://127.0.0.1:${PORT_LLM}/health" >/dev/null; then
    break
  fi
  sleep 1
done

source "${ROOT_DIR}/.venv/bin/activate"
exec python carrot.webtool/main.py --backend llama_cpp --url "http://127.0.0.1:${PORT_LLM}/v1" --log-session
