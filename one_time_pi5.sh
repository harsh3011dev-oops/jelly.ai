#!/usr/bin/env bash
set -euo pipefail

# One-time setup & launch for Raspberry Pi 5 (8 GB)
# Usage: bash one_time_pi5.sh [piet@<SPARK_IP_OR_TAILSCALE>]
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

SPARK_HOST="${1:-${SPARK_HOST:-}}"
MODEL_PATH="${ROOT_DIR}/models/jelly-qwen2.5-1.5b-Q4_K_M.gguf"
COLLEGE_DB_PATH="${ROOT_DIR}/data/college/piet_rag.db"

if [[ ! -f "${MODEL_PATH}" ]]; then
  if [[ -n "${SPARK_HOST}" ]]; then
    echo "[0/4] Copying Q4_K_M GGUF (941 MB) from ${SPARK_HOST}..."
    scp "${SPARK_HOST}:/home/piet/Documents/harsh/exports/final_v2_2/jelly-qwen2.5-1.5b-Q4_K_M.gguf" "${MODEL_PATH}"
  else
    echo "Model missing: ${MODEL_PATH}"
    echo "Re-run with Spark address: bash one_time_pi5.sh piet@<SPARK_IP_OR_TAILSCALE>"
    exit 1
  fi
fi

if [[ ! -f "${COLLEGE_DB_PATH}" ]]; then
  if [[ -n "${SPARK_HOST}" ]]; then
    echo "[0/4] Copying PIET college DB (25 MB) from ${SPARK_HOST}..."
    scp "${SPARK_HOST}:/home/piet/Documents/harsh/data/college/piet_rag.db" "${COLLEGE_DB_PATH}"
  else
    echo "College DB missing: ${COLLEGE_DB_PATH}"
    echo "Re-run with Spark address: bash one_time_pi5.sh piet@<SPARK_IP_OR_TAILSCALE>"
    exit 1
  fi
fi

if [[ ! -x "${HOME}/llama.cpp/build/bin/llama-server" || ! -d "${ROOT_DIR}/.venv" ]]; then
  bash "${ROOT_DIR}/install_pi5.sh"
fi

if [[ "${ENABLE_FUNNEL:-1}" == "1" ]] && command -v tailscale >/dev/null 2>&1; then
  bash "${ROOT_DIR}/tailscale_funnel.sh" || echo "[WARN] Tailscale Funnel skipped (run 'sudo tailscale up' first if needed)."
fi

exec bash "${ROOT_DIR}/start_jelly_pi.sh"
