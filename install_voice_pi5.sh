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

echo "[3/3] Downloading Piper MIT English voice (en_US-lessac-medium)..."
VOICE_DIR="${HOME}/.local/share/piper_voices"
mkdir -p "${VOICE_DIR}"
if [[ ! -f "${VOICE_DIR}/en_US-lessac-medium.onnx" ]]; then
  curl -fsSL -o "${VOICE_DIR}/en_US-lessac-medium.onnx"     "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx"
  curl -fsSL -o "${VOICE_DIR}/en_US-lessac-medium.onnx.json"     "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json"
fi

echo "Done! Restart Jelly Pi API with: bash start_jelly_pi.sh"
