#!/usr/bin/env bash
set -euo pipefail

# Run on Raspberry Pi 5 (64-bit Raspberry Pi OS Bookworm/Trixie)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

echo "[1/3] Installing system deps and building llama.cpp native ARM64..."
sudo apt-get update
sudo apt-get install -y git build-essential cmake libcurl4-openssl-dev python3-venv python3-pip curl

if [[ ! -x "${HOME}/llama.cpp/build/bin/llama-server" ]]; then
  if [[ ! -d "${HOME}/llama.cpp" ]]; then
    git clone https://github.com/ggerganov/llama.cpp.git "${HOME}/llama.cpp"
  fi
  cmake -S "${HOME}/llama.cpp" -B "${HOME}/llama.cpp/build" -DGGML_NATIVE=ON -DGGML_CUDA=OFF
  cmake --build "${HOME}/llama.cpp/build" --target llama-server -j4
fi

echo "[2/3] Creating slim Python runtime venv (zero torch/transformers)..."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r carrot.webtool/requirements.txt

if [[ ! -f "${ROOT_DIR}/models/jelly-qwen2.5-1.5b-Q4_K_M.gguf" || ! -f "${ROOT_DIR}/data/college/piet_rag.db" ]]; then
  echo "[WARN] Local model or private college DB missing on Pi:"
  [[ ! -f "${ROOT_DIR}/models/jelly-qwen2.5-1.5b-Q4_K_M.gguf" ]] && echo "  - Missing: ${ROOT_DIR}/models/jelly-qwen2.5-1.5b-Q4_K_M.gguf"
  [[ ! -f "${ROOT_DIR}/data/college/piet_rag.db" ]] && echo "  - Missing: ${ROOT_DIR}/data/college/piet_rag.db"
  echo "Copy them directly from DGX Spark:"
  echo "  scp piet@<SPARK_IP>:/home/piet/Documents/harsh/exports/final_v2_2/jelly-qwen2.5-1.5b-Q4_K_M.gguf ${ROOT_DIR}/models/"
  echo "  scp piet@<SPARK_IP>:/home/piet/Documents/harsh/data/college/piet_rag.db ${ROOT_DIR}/data/college/"
else
  echo "[3/3] Ready! Start Jelly + NOVA API with: bash start_jelly_pi.sh"
fi
