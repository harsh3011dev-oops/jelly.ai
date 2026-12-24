# Jelly AI — Offline-First Campus Voice & Video Robot

**Jelly** is a 3-tier edge AI assistant built around a fine-tuned **Qwen 2.5 1.5B** model (`llama.cpp`), **NOVA** grounded RAG + web verification pipeline, **Raspberry Pi 5** audio/media server, and an **ESP32-S3** animated avatar display with hands-free voice and live video streaming.

---

## Hardware & Live Demos

| ESP32-S3 Avatar Client (`READY (SPEAK)`) | Demo 1 (`41.7s`) | Demo 2 (`60.7s`) |
| :---: | :---: | :---: |
| <img src="assets/jelly_esp32_ready.jpg" alt="Jelly ESP32-S3 Ready" width="320" /> | <a href="https://github.com/harsh3011dev-oops/jelly.ai/blob/main/assets/jelly_demo_1.mp4"><img src="assets/jelly_demo_1_preview.gif" alt="Jelly Demo 1 GIF" width="170" /></a><br/>[▶ Watch Demo 1 (MP4)](https://github.com/harsh3011dev-oops/jelly.ai/blob/main/assets/jelly_demo_1.mp4) | <a href="https://github.com/harsh3011dev-oops/jelly.ai/blob/main/assets/jelly_demo_2.mp4"><img src="assets/jelly_demo_2_preview.gif" alt="Jelly Demo 2 GIF" width="260" /></a><br/>[▶ Watch Demo 2 (MP4)](https://github.com/harsh3011dev-oops/jelly.ai/blob/main/assets/jelly_demo_2.mp4) |

**Direct Video Links:**
- **Demo 1 (41.7s, Voice + Lip-Sync):** https://github.com/harsh3011dev-oops/jelly.ai/blob/main/assets/jelly_demo_1.mp4 ([direct download](https://github.com/harsh3011dev-oops/jelly.ai/raw/main/assets/jelly_demo_1.mp4))
- **Demo 2 (60.7s, Full Landscape Demo):** https://github.com/harsh3011dev-oops/jelly.ai/blob/main/assets/jelly_demo_2.mp4 ([direct download](https://github.com/harsh3011dev-oops/jelly.ai/raw/main/assets/jelly_demo_2.mp4))

---

## Architecture

```text
[DGX Spark — Training, Build & Dev Host]
  ├── LoRA SFT (bf16) -> Merge -> F16 GGUF -> imatrix -> Q8_0 / Q5_K_M / Q4_K_M
  └── arduino-cli (ESP32-S3 N16R8: 16 MB Flash, 8 MB OPI PSRAM)
          │
          │ USB (/dev/ttyACM0, 115200) / Wi-Fi OTA (:3232)
          ▼
[ESP32-S3 Client — esp32_jelly/jelly_esp32_s3/]
  ├── INMP441 I2S Mic (16 kHz, 32→16-bit RX transform, hands-free VAD + non-blocking DMA)
  ├── 1.8" ST7735 TFT (INITR_BLACKTAB, 160x128 RGB, 32 MHz SPI, TJpgDec)
  ├── MAX98357A I2S Amp (optional onboard speaker fallback)
  └── WiFi.setSleep(false), auto-reconnect, PSRAM audio/JPEG buffers
          │
          │ HTTPS (Tailscale Funnel) / HTTP/1.0 NDJSON & binary MJPEG
          ▼
[Raspberry Pi 5 Server (8 GB) — carrot.webtool/api/]
  ├── llama-server (127.0.0.1:8080, Qwen2.5-1.5B Q8_0 GGUF, -c 4096)
  ├── FastAPI + Uvicorn (0.0.0.0:8000)
  ├── NOVA Orchestrator (College RAG + India KB + Live Web Search + TTL DB cache)
  ├── Voice: faster-whisper (base.en, int8 CPU) + Kokoro v1.0 ONNX (Voice #4) -> Pi BT Speaker
  ├── Video: yt-dlp (<=360p H.264/MP4) + ffmpeg (12 fps 160x128 MJPEG + Pi BT audio)
  └── MusicPlugin: ~/jelly_music/ local 0ms + 4h URL cache + mpv / ffmpeg
```

---

## Core Specs

### Model & Fine-Tuning
| Spec | Value |
| :--- | :--- |
| Base Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Method | LoRA SFT (`peft` 0.18.1, `CAUSAL_LM`, `bf16`) |
| LoRA Config | `r=16`, `alpha=32`, `dropout=0.05`, targets: `q/k/v/o/gate/up/down_proj` |
| Dataset | `robot_sft_v2_2r2.jsonl` (`10,775` rows, `val_size=0.03`, `cutoff_len=2048`) |
| Training | Effective batch `32` (`2 × 16`), `lr=2.0e-4` cosine, `2.0` epochs (`654` steps) |
| Runtime / Loss | `3,893.8 s` (`~65 min`), final `train_loss=1.0516`, best `checkpoint-600` (`eval_loss=1.149260`) |
| Quantization | `llama-imatrix` (`196` activations, `160` train samples) → **`Q8_0` (`1.6 GB`)**, `Q5_K_M` (`1.1 GB`), `Q4_K_M` (`941 MB`) |
| Pi 5 Memory Footprint | `llama-server Q8_0 (-c 4096)` `~3.19 GiB` + `uvicorn` `~92 MiB` = **`~3.28 GiB` total** |

### Voice, Video & Music Pipeline
- **STT:** `faster-whisper` (`base.en`, int8 CPU) with pure-NumPy WAV decoding and campus acronym normalization (`PIET`, etc.).
- **TTS:** **Kokoro v1.0 ONNX** Voice #4 (`60% hf_beta + 40% bf_isabella`, `speed=0.93`, `lang="en-gb"`) played directly on the Raspberry Pi Bluetooth speaker.
- **Streaming Latency:** `POST /v1/voice/stream` streams NDJSON (`transcript` → per-sentence `speak` + `lips` → `done`) so Jelly starts speaking and lip-syncing as soon as the first sentence is ready.
- **Video Streaming:** `yt-dlp -J` selects fast HTTPS `<=360p` H.264/MP4 + M4A; `ffmpeg` streams `[4-byte len][JPEG]` `160×128` frames @ `12 fps` over HTTP/1.0 while audio plays on the Pi Bluetooth speaker.
- **Low-Latency Music (`carrot.webtool/api/music_plugin.py`):**
  - Checks local offline folder `~/jelly_music/` first (`0 ms`),
  - 4-hour JSON URL cache (`~/.cache/jelly_music/url_cache.json`),
  - Fast `yt-dlp -f "bestaudio[ext=m4a]/bestaudio" --print title --print url`,
  - Plays via `mpv --no-video` (fallback: `ffmpeg → pw-play/paplay/aplay`).
- **Mid-Playback Voice Stop:** Say **`"Jelly stop it"`** during any video or song (`POST /v1/media/stop_check` via non-blocking ESP-IDF `i2s_channel_read(..., timeout=0)`). Playback stops immediately, the avatar screen returns, and Jelly speaks **`"Please ask your next question."`** (Background lyrics or a bare `"stop"` do not interrupt playback.)

### Hardware Stack
- **Compute Server:** Raspberry Pi 5 (8 GB RAM, 64-bit OS, 5 V / 5 A supply, active cooling) + Bluetooth speaker.
- **Avatar / Mic Node:** OceanLabz **ESP32-S3 N16R8** (`16 MB` Flash, `8 MB` OPI PSRAM, partition `app3M_fat9M_16MB`).
- **Display:** `1.8" SPI ST7735` TFT (`160×128` landscape RGB, `INITR_BLACKTAB`, `32 MHz` SPI).
- **Audio:** `INMP441` I2S MEMS mic (`I2S_NUM_0`) + optional `MAX98357A` I2S amp (`I2S_NUM_1`).

---

## API Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Backend status, DB chunk counts, free RAM/disk, versions |
| `POST /v1/chat` / `/v1/chat/stream` | Text query and SSE streaming |
| `POST /v1/voice` / `/v1/voice/stream` | Audio upload → STT → NDJSON streaming TTS + lip-sync |
| `GET /v1/tts/{id}.{wav,pcm}` | Cached TTS audio clip |
| `GET /v1/tts/{id}/play_pi` | Play cached clip on Pi BT speaker + return lip timeline |
| `GET /v1/tts/next_question/play_pi` | Play `"Please ask your next question."` prompt on Pi BT |
| `GET /v1/video/frames` | `12 fps` `160×128` MJPEG stream (`id`, `url`, `fps`, `start`, `audio`, `demo`) |
| `GET /v1/video/audio` | Raw `s16le` video audio stream |
| `GET /v1/music/status` / `POST /v1/music/stop` | Music playback status and stop |
| `POST /v1/media/stop_check` | Mid-playback `"Jelly stop it"` voice check |
| `POST /v1/session/reset` | Clear conversation context |

---

## Quick Start (Raspberry Pi 5)

> **Privacy Note:** Private college DB (`data/college/piet_rag.db`) and model weights (`models/*.gguf`) are excluded from this public repo by `.gitignore`. Copy them via `scp` from your build host.

### 1. First-Time Setup
```bash
git clone https://github.com/harsh3011dev-oops/jelly.ai.git ~/jelly_pi5_deploy
cd ~/jelly_pi5_deploy
bash one_time_pi5.sh
bash install_voice_pi5.sh
sudo apt-get install -y mpv
bash tailscale_funnel.sh
```
See [ALL_COMMANDS_OF_RASPBERRY.md](ALL_COMMANDS_OF_RASPBERRY.md) and [README_PI5_ESP32.md](README_PI5_ESP32.md) for full step-by-step setup.

### 2. Update & Run
```bash
cd ~/jelly_pi5_deploy && git pull origin main && bash start_jelly_pi.sh
```

### 3. Flash ESP32-S3 Firmware
Open `esp32_jelly/jelly_esp32_s3/jelly_esp32_s3.ino` (FQBN: `esp32:esp32:esp32s3:FlashMode=dio,FlashSize=16M,PartitionScheme=app3M_fat9M_16MB,PSRAM=opi,CDCOnBoot=default`) and configure Wi-Fi/URL over USB serial (`115200`):
```text
SET_WIFI YourWiFiName|YourWiFiPassword
SET_URL https://<your-pi>.tailnet.ts.net
STATUS
```

---

## Testing & Verification
- Voice, video, music, and `"Jelly stop it"` suite (`carrot.webtool/tests/test_voice_video_api.py`): **`12 passed in 3.83s`**
- ESP32-S3 firmware (`jelly_esp32_s3.ino`): **`1,303,840 bytes` (`41%` flash), `60,588 bytes` (`18%` RAM)**
- Public repo leak check: **`0` `.gguf`, `0` `piet_rag.db`, `0` `.log`, `0` credentials tracked**
