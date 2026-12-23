# Jelly - PIET Campus Robot (Raspberry Pi 5 8GB + Tailscale Funnel + ESP32)

> **Public GitHub Note:** `models/jelly-qwen2.5-1.5b-Q8_0.gguf` (`1.6 GiB`) and `data/college/piet_rag.db` (`25 MB` private college DB) are excluded by `.gitignore` so GitHub stays fast and never publishes internal college records. Copy both directly from DGX Spark via `scp` (automatic in `one_time_pi5.sh`).

## 1. Push Code + Public KB from DGX Spark
```bash
cd /home/piet/Documents/harsh/exports/jelly_pi5_deploy
git push -u origin main
```

## 2. One-Time Clone + Model & College DB Copy + Install + Start + Funnel on Raspberry Pi 5
```bash
git clone https://github.com/harsh3011dev-oops/jelly.ai.git ~/jelly_pi5_deploy && cd ~/jelly_pi5_deploy && bash one_time_pi5.sh piet@<SPARK_IP_OR_TAILSCALE>
```

Or step-by-step:
```bash
git clone https://github.com/harsh3011dev-oops/jelly.ai.git ~/jelly_pi5_deploy
scp piet@<SPARK_IP_OR_TAILSCALE>:/home/piet/Documents/harsh/exports/final_v2_2/jelly-qwen2.5-1.5b-Q8_0.gguf ~/jelly_pi5_deploy/models/
scp piet@<SPARK_IP_OR_TAILSCALE>:/home/piet/Documents/harsh/data/college/piet_rag.db ~/jelly_pi5_deploy/data/college/
cd ~/jelly_pi5_deploy && bash install_pi5.sh
```

## 3. Start Jelly API + Tailscale Funnel on Raspberry Pi 5
- Terminal 1 (starts `llama-server` Q8_0 on `:8080` + NOVA FastAPI on `:8000`):
  ```bash
  cd ~/jelly_pi5_deploy && bash start_jelly_pi.sh
  ```
- Enable HTTPS Funnel for ESP32:
  ```bash
  cd ~/jelly_pi5_deploy && bash tailscale_funnel.sh
  ```
- Local terminal REPL mode (`Ask Jelly >>`):
  ```bash
  cd ~/jelly_pi5_deploy && bash start_jelly_cli.sh
  ```

## 4. ESP32 Mic + Speaker + Video Display Flow
- **Endpoints exposed over Tailscale Funnel (`https://<pi>.<tailnet>.ts.net`):**
  - `GET /health`
  - `POST /v1/chat` (`{"session_id": "esp32-1", "message": "<english_text>", "want_tts": true}`)
  - `POST /v1/voice?sample_rate=16000&tts=1` (raw WAV / 16kHz s16le PCM body from INMP441 mic -> returns `transcript`, `answer`, `tts_pcm_url`, `video_frames_url`)
  - `GET /v1/tts/{id}.pcm` (16kHz mono PCM for MAX98357A speaker)
  - `GET /v1/video/frames?id=<vid>&w=160&h=128&fps=10` (binary `[uint32_le len][jpeg]` stream for ST7735 1.8" TFT)
  - `POST /v1/chat/stream` (SSE sentence events)
- **Pi Voice/Video setup (after `install_pi5.sh`):** run `bash install_voice_pi5.sh` once on Raspberry Pi 5.
- **ESP32 Firmware:** [esp32_jelly/jelly_esp32_s3/jelly_esp32_s3.ino](esp32_jelly/jelly_esp32_s3/jelly_esp32_s3.ino) (OceanLabz ESP32-S3 N16R8 pinout).

## 5. Continuous Web Scrape Learning
- Verified web scrapes save automatically into `carrot.webtool/data/news_database.db` (30-day TTL for durable facts, `NEWS_DB_MAX_MB=256`) and `data/india/india_kb.db`.
- Clean verified Q&A turns append to `carrot.webtool/data/web_qa_harvest.jsonl` (max 32 MiB) so you can copy them back to DGX Spark for future LoRA retraining.
