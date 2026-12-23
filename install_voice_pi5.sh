#!/usr/bin/env bash
set -euo pipefail

# Optional Voice (STT/TTS) + ESP32 TFT Video Link dependencies for Raspberry Pi 5
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

echo "[1/3] Installing ffmpeg & espeak-ng fallback..."
sudo apt-get update
sudo apt-get install -y ffmpeg espeak-ng

echo "[2/3] Installing faster-whisper, piper-tts, and yt-dlp into .venv (zero PyTorch)..."
source "${ROOT_DIR}/.venv/bin/activate"
pip install -r carrot.webtool/requirements-voice.txt

echo "[3/3] Downloading Kokoro-82M int8 Indian-English voice (hf_beta + bf_isabella)..."
KDIR="${HOME}/.local/share/kokoro_onnx"
mkdir -p "${KDIR}"
if [[ ! -f "${KDIR}/kokoro-v1.0.int8.onnx" ]]; then
  curl -fL --retry 2 -o "${KDIR}/kokoro-v1.0.int8.onnx"     "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx"
fi
if [[ ! -f "${KDIR}/voices-v1.0.bin" ]]; then
  curl -fL --retry 2 -o "${KDIR}/voices-v1.0.bin"     "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
fi

echo "Done! Restart Jelly Pi API with: bash start_jelly_pi.sh"
