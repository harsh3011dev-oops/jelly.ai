# All Commands for Raspberry Pi 5 (8 GB) -> Tailscale Funnel -> ESP32

Ye saare commands **Raspberry Pi 5 (64-bit Raspberry Pi OS Bookworm / Trixie)** ke terminal mein step-by-step chalane hain.

---

## Shortcut (Sirf 1 Command — Sab Ek Saath)
Agar Raspberry Pi par `git` aur `tailscale` ready hain, aur aapko Spark ka IP (`<SPARK_IP>`) pata hai:
```bash
git clone https://github.com/harsh3011dev-oops/jelly.ai.git ~/jelly_pi5_deploy && cd ~/jelly_pi5_deploy && bash one_time_pi5.sh piet@<SPARK_IP>
```
*(Agar step-by-step chalana hai to neeche Command 1 se Command 9 tak chalayein.)*

---

## Step-by-Step Complete Commands on Raspberry Pi 5

### 1. System Update aur Git + Curl Install karein
```bash
sudo apt-get update && sudo apt-get install -y git curl tmux
```

### 2. Tailscale Install & Login karein (Spark aur ESP32 connection ke liye)
```bash
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up
```
*(Browser link khulega — apne Tailscale account se login karein. Note: Funnel ke liye Tailscale Admin -> DNS -> **Enable HTTPS Certificates** aur **Funnel** enabled hona chahiye.)*

Spark ka Tailscale/LAN IP check karne ke liye:
```bash
tailscale status
```

### 3. GitHub se Jelly Repo Clone karein
*(Public repo hai — token/password nahi lagega.)*
```bash
git clone https://github.com/harsh3011dev-oops/jelly.ai.git ~/jelly_pi5_deploy
cd ~/jelly_pi5_deploy
```

### 4. Model (`1.6 GiB`) aur College DB (`25 MB`) Spark se Copy karein
*(Dono files privacy/size ke kaaran GitHub par nahi hain; `<SPARK_IP>` ki jagah Spark ka IP ya Tailscale IP daalein.)*
```bash
scp piet@<SPARK_IP>:/home/piet/Documents/harsh/exports/final_v2_2/jelly-qwen2.5-1.5b-Q8_0.gguf ~/jelly_pi5_deploy/models/
scp piet@<SPARK_IP>:/home/piet/Documents/harsh/data/college/piet_rag.db ~/jelly_pi5_deploy/data/college/
```
Check karein dono files aa gayi hain:
```bash
ls -lh ~/jelly_pi5_deploy/models/jelly-qwen2.5-1.5b-Q8_0.gguf ~/jelly_pi5_deploy/data/college/piet_rag.db
```

### 5. `llama.cpp` ARM64 Build + Python `.venv` Install karein
```bash
cd ~/jelly_pi5_deploy && bash install_pi5.sh
```

### 6. Jelly LLM (`:8080`) + NOVA FastAPI Server (`:8000`) Start karein
Background session mein chalane ke liye (`tmux` taaki SSH band hone par bhi chalta rahe):
```bash
tmux new -s jelly
cd ~/jelly_pi5_deploy && bash start_jelly_pi.sh
```
*(`Ctrl+B` dabakar `D` dabayein to session background mein chalta rahega. Wapas dekhne ke liye: `tmux attach -t jelly`. Local terminal REPL test ke liye: `cd ~/jelly_pi5_deploy && bash start_jelly_cli.sh`.)*

### 7. Tailscale Funnel ON karein (ESP32 ko HTTPS Endpoint Dene ke Liye)
```bash
cd ~/jelly_pi5_deploy && bash tailscale_funnel.sh
```
Isse aapka public HTTPS URL print hoga, jaise:
`https://<your-pi-name>.<tailnet>.ts.net`

*(Note: Tailscale Funnel **443 HTTPS** par chal kar Pi ke local **http://127.0.0.1:8000** FastAPI server par forward karta hai — isliye ESP32 se direct `https://<your-pi-name>.<tailnet>.ts.net` call karein, port number nahi lagana hota.)*

---

## 8. Verify & Test Commands (Pi par ya Kisi Bhi Device se)

1. **Local Health Check (Pi ke andar):**
```bash
curl -s http://127.0.0.1:8000/health | python3 -m json.tool
```

2. **Public Tailscale Funnel Health Check (jo ESP32 use karega):**
```bash
curl -s https://<your-pi-name>.<tailnet>.ts.net/health
```
*(Verify karein `status: "ok"`, `college_db_available: true`, `college_chunks: 9966`.)*

3. **Chat API Test (`POST /v1/chat`):**
```bash
curl -s -X POST https://<your-pi-name>.<tailnet>.ts.net/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "esp32-1", "message": "who is chairman of piet"}'
```

4. **Streaming TTS Test (`POST /v1/chat/stream`):**
```bash
curl -N -X POST https://<your-pi-name>.<tailnet>.ts.net/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"session_id": "esp32-1", "message": "tell me about piet"}'
```

5. **Conversation Context Reset (`POST /v1/session/reset`):**
```bash
curl -s -X POST https://<your-pi-name>.<tailnet>.ts.net/v1/session/reset \
  -H "Content-Type: application/json" \
  -d '{"session_id": "esp32-1"}'
```

---

## 9. ESP32 Connection Details (`carrot.webtool/api/server.py`)
- **Base URL:** `https://<your-pi-name>.<tailnet>.ts.net`
- **Chat Endpoint:** `POST /v1/chat`
- **Request JSON:**
  ```json
  {
    "session_id": "esp32-1",
    "message": "user spoken English text here"
  }
  ```
- **Response JSON:**
  ```json
  {
    "answer": "Sh. Hari Om Tayal is Chairman of PIET ...",
    "route": "COLLEGE",
    "sources": [{"title": "...", "url": "..."}],
    "blocked": false,
    "latency_ms": 355,
    "truth_state": "VERIFIED",
    "model_version": "...",
    "data_version": "..."
  }
  ```
- **Voice Hardware Flow:** ESP32 INMP441 Mic (`POST /v1/voice`) -> Pi `faster-whisper` STT -> Jelly NOVA -> Pi `piper` TTS (`GET /v1/tts/{id}.pcm`) -> ESP32 `MAX98357A` Speaker + `1.8" ST7735` TFT (`GET /v1/video/frames`).
- **Pi par voice/video support enable karne ke liye:**
  ```bash
  cd ~/jelly_pi5_deploy && git pull origin main && bash install_voice_pi5.sh
  ```

---

## 10. Later Maintenance (Update Pull & Web Scrape Data Back to Spark)
- **Pi par code update pull karne ke liye:**
  ```bash
  cd ~/jelly_pi5_deploy && git pull origin main
  ```
- **Web se learn hua naya Q&A data Spark par wapas bhejne ke liye (future LoRA retraining):**
  ```bash
  scp ~/jelly_pi5_deploy/carrot.webtool/data/web_qa_harvest.jsonl piet@<SPARK_IP>:/home/piet/Documents/harsh/carrot.webtool/data/
  ```
