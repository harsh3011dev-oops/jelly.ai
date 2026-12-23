/*
 * Jelly AI - OceanLabz ESP32-S3 AI Starter Kit Firmware
 * -------------------------------------------------------------------------
 * Hardware (Standard OceanLabz ESP32-S3 Camera + Voice + 1.8" TFT Kit):
 *   - INMP441 I2S Mic     : SCK=GPIO 2, WS=GPIO 1, SD=GPIO 42 (L/R -> GND)
 *   - MAX98357A I2S Amp   : BCLK=GPIO 40, LRC=GPIO 41, DIN=GPIO 39 (VIN -> 5V)
 *   - 1.8" ST7735 TFT SPI : BL=GPIO 38, SCK=GPIO 19, MOSI=GPIO 20,
 *                           DC=GPIO 47, CS=GPIO 45, RST=GPIO 21
 *   - Push-to-Talk Button : BOOT button (GPIO 0, active LOW)
 *
 * Features:
 *   1. Hold BOOT (GPIO 0) to speak -> records 16 kHz PCM in PSRAM -> POST /v1/voice
 *   2. Shows transcript & Jelly answer on 1.8" TFT and speaks TTS audio on MAX98357A
 *   3. When user asks Jelly to open a link / play a video -> streams 160x128 JPEG
 *      frames from /v1/video/frames directly onto the ST7735 TFT display
 *   4. USB Serial interactive setup & testing (no hardcoded Wi-Fi secrets):
 *        SET_WIFI <ssid>|<password>
 *        SET_URL <https://pi.tailnet.ts.net or http://ip:8000>
 *        ASK <question>
 *        VIDEO <url or topic>
 *        STATUS
 */

#include <Arduino.h>
#include <ArduinoJson.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ST7735.h>
#include <ESP_I2S.h>
#include <HTTPClient.h>
#include <Preferences.h>
#include <SPI.h>
#include <TJpg_Decoder.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>

// ── OceanLabz ESP32-S3 Pin Map ────────────────────────────────────────────
#define MIC_SCK   2
#define MIC_WS    1
#define MIC_SD   42

#define SPK_BCLK 40
#define SPK_LRC  41
#define SPK_DIN  39

#define TFT_BL   38
#define TFT_SCK  19
#define TFT_MOSI 20
#define TFT_DC   47
#define TFT_CS   45
#define TFT_RST  21

#define BTN_PTT   0

static constexpr uint32_t AUDIO_SAMPLE_RATE = 16000;
static constexpr size_t   MAX_REC_SECONDS   = 8;
static constexpr size_t   MAX_REC_BYTES     = AUDIO_SAMPLE_RATE * 2 * MAX_REC_SECONDS; // ~256 KB
static constexpr size_t   MAX_JPG_FRAME_LEN = 65536;

// ── Globals ───────────────────────────────────────────────────────────────
SPIClass tftSPI(FSPI);
Adafruit_ST7735 tft(&tftSPI, TFT_CS, TFT_DC, TFT_RST);
I2SClass i2sMic;
I2SClass i2sSpk;
Preferences prefs;

String wifiSsid = "";
String wifiPass = "";
String baseUrl  = "";

uint8_t *recBuf   = nullptr;
uint8_t *jpgBuf   = nullptr;
bool     micReady = false;
bool     spkReady = false;
bool     tftReady = false;

// ── Display Helpers ───────────────────────────────────────────────────────
bool tftJpgCallback(int16_t x, int16_t y, uint16_t w, uint16_t h, uint16_t *bitmap) {
  if (y >= tft.height()) return false;
  tft.drawRGBBitmap(x, y, bitmap, w, h);
  return true;
}

void drawStatusScreen(const String &header, const String &body, uint16_t hdrColor = ST77XX_CYAN) {
  if (!tftReady) return;
  tft.fillScreen(ST77XX_BLACK);
  tft.fillRect(0, 0, 160, 18, 0x000F);
  tft.setTextWrap(false);
  tft.setTextSize(1);
  tft.setTextColor(hdrColor);
  tft.setCursor(4, 5);
  tft.print(header.substring(0, 25));

  tft.setTextWrap(true);
  tft.setTextColor(ST77XX_WHITE);
  tft.setCursor(4, 24);
  tft.print(body.substring(0, 190));
}

// ── Config & Wi-Fi ────────────────────────────────────────────────────────
void loadConfig() {
  prefs.begin("jelly", true);
  wifiSsid = prefs.getString("ssid", "");
  wifiPass = prefs.getString("pass", "");
  baseUrl  = prefs.getString("url", "");
  prefs.end();
  baseUrl.trim();
  while (baseUrl.endsWith("/")) baseUrl.remove(baseUrl.length() - 1);
}

void saveConfig(const String &ssid, const String &pass, const String &url) {
  prefs.begin("jelly", false);
  if (ssid.length() > 0) prefs.putString("ssid", ssid);
  prefs.putString("pass", pass);
  if (url.length() > 0) prefs.putString("url", url);
  prefs.end();
  loadConfig();
}

bool ensureWiFi(uint32_t timeoutMs = 12000) {
  if (WiFi.status() == WL_CONNECTED) return true;
  if (wifiSsid.length() == 0) {
    Serial.println("[WIFI] Missing SSID. Send: SET_WIFI <ssid>|<password>");
    drawStatusScreen("Jelly Setup", "Send over Serial:\nSET_WIFI ssid|pass\nSET_URL http://...", ST77XX_YELLOW);
    return false;
  }
  Serial.printf("[WIFI] Connecting to %s...\n", wifiSsid.c_str());
  drawStatusScreen("Connecting WiFi", wifiSsid, ST77XX_YELLOW);
  WiFi.mode(WIFI_STA);
  WiFi.begin(wifiSsid.c_str(), wifiPass.c_str());
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - t0) < timeoutMs) {
    delay(250);
    Serial.print(".");
  }
  Serial.println();
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("[WIFI] Connected! IP=%s\n", WiFi.localIP().toString().c_str());
    drawStatusScreen("Jelly Ready", "IP: " + WiFi.localIP().toString() + "\nHold BOOT to talk!", ST77XX_GREEN);
    return true;
  }
  Serial.println("[WIFI] Connection failed.");
  drawStatusScreen("WiFi Failed", "Check SSID/Pass:\nSET_WIFI ssid|pass", ST77XX_RED);
  return false;
}

// ── HTTP Helper (Auto HTTP / HTTPS) ───────────────────────────────────────
bool beginHttpUrl(HTTPClient &http, WiFiClient &plainClient, WiFiClientSecure &tlsClient, const String &fullUrl) {
  if (fullUrl.startsWith("https://")) {
    tlsClient.setInsecure();
    return http.begin(tlsClient, fullUrl);
  }
  return http.begin(plainClient, fullUrl);
}

String makeFullUrl(const String &pathOrUrl) {
  if (pathOrUrl.startsWith("http://") || pathOrUrl.startsWith("https://")) return pathOrUrl;
  if (pathOrUrl.startsWith("/")) return baseUrl + pathOrUrl;
  return baseUrl + "/" + pathOrUrl;
}

// ── Audio Playback (MAX98357A) ────────────────────────────────────────────
void playPcmFromUrl(const String &ttsPcmPath) {
  if (!spkReady || ttsPcmPath.length() == 0 || baseUrl.length() == 0) return;
  String fullUrl = makeFullUrl(ttsPcmPath);
  WiFiClient plainClient;
  WiFiClientSecure tlsClient;
  HTTPClient http;
  http.setTimeout(20000);
  if (!beginHttpUrl(http, plainClient, tlsClient, fullUrl)) return;

  int code = http.GET();
  if (code != 200) {
    Serial.printf("[TTS] HTTP %d\n", code);
    http.end();
    return;
  }

  WiFiClient *stream = http.getStreamPtr();
  int total = http.getSize();
  uint8_t buf[2048];
  int readTotal = 0;

  while (http.connected() && (total < 0 || readTotal < total)) {
    if (digitalRead(BTN_PTT) == LOW) break; // Allow interrupt by pressing BOOT
    size_t avail = stream->available();
    if (avail > 0) {
      size_t toRead = min(avail, sizeof(buf));
      int n = stream->readBytes(buf, toRead);
      if (n > 0) {
        i2sSpk.write(buf, n);
        readTotal += n;
      }
    } else {
      delay(2);
    }
  }
  http.end();
}

// ── Video Frame Stream Player (1.8" ST7735) ───────────────────────────────
bool readExactBytes(WiFiClient *stream, uint8_t *dst, size_t targetLen, uint32_t timeoutMs = 8000) {
  size_t got = 0;
  uint32_t t0 = millis();
  while (got < targetLen) {
    if (digitalRead(BTN_PTT) == LOW) return false;
    size_t avail = stream->available();
    if (avail > 0) {
      int n = stream->readBytes(dst + got, min(avail, targetLen - got));
      if (n > 0) {
        got += n;
        t0 = millis();
        continue;
      }
    }
    if (!stream->connected() && avail == 0) return false;
    if ((millis() - t0) > timeoutMs) return false;
    delay(2);
  }
  return true;
}

void playVideoFromUrl(const String &framesPath) {
  if (!tftReady || !jpgBuf || framesPath.length() == 0 || baseUrl.length() == 0) return;
  String fullUrl = makeFullUrl(framesPath);
  Serial.printf("[VIDEO] Streaming frames: %s\n", fullUrl.c_str());
  drawStatusScreen("Loading Video...", fullUrl, ST77XX_MAGENTA);

  WiFiClient plainClient;
  WiFiClientSecure tlsClient;
  HTTPClient http;
  http.setTimeout(30000);
  if (!beginHttpUrl(http, plainClient, tlsClient, fullUrl)) return;

  int code = http.GET();
  if (code != 200) {
    Serial.printf("[VIDEO] HTTP %d\n", code);
    drawStatusScreen("Video Error", "HTTP " + String(code), ST77XX_RED);
    http.end();
    return;
  }

  WiFiClient *stream = http.getStreamPtr();
  uint32_t framesRendered = 0;

  while (http.connected()) {
    uint8_t hdr[4];
    if (!readExactBytes(stream, hdr, 4, 12000)) break;
    uint32_t frameLen = (uint32_t)hdr[0] | ((uint32_t)hdr[1] << 8) | ((uint32_t)hdr[2] << 16) | ((uint32_t)hdr[3] << 24);
    if (frameLen == 0) {
      Serial.println("[VIDEO] End of stream.");
      break;
    }
    if (frameLen > MAX_JPG_FRAME_LEN) {
      Serial.printf("[VIDEO] Frame too large: %u\n", frameLen);
      break;
    }
    if (!readExactBytes(stream, jpgBuf, frameLen, 8000)) break;
    TJpgDec.drawJpg(0, 0, jpgBuf, frameLen);
    framesRendered++;
  }

  http.end();
  Serial.printf("[VIDEO] Rendered %u frames.\n", framesRendered);
  drawStatusScreen("Jelly Ready", "Video done (" + String(framesRendered) + " frames).\nHold BOOT to talk!", ST77XX_GREEN);
}

// ── Handle JSON Response from /v1/chat or /v1/voice ───────────────────────
void handleJellyResponse(const String &jsonBody, bool isVoiceResponse) {
  JsonDocument doc;
  DeserializationError err = deserializeJson(doc, jsonBody);
  if (err) {
    Serial.printf("[JSON] Parse error: %s\n", err.c_str());
    drawStatusScreen("JSON Error", jsonBody, ST77XX_RED);
    return;
  }

  String transcript = doc["transcript"] | "";
  String answer     = doc["answer"] | "";
  String route      = doc["route"] | "UNKNOWN";
  String ttsPcmUrl  = doc["tts_pcm_url"] | "";
  String framesUrl  = doc["video_frames_url"] | "";

  if (isVoiceResponse && transcript.length() > 0) {
    Serial.printf("[YOU]: %s\n", transcript.c_str());
  }
  Serial.printf("[JELLY (%s)]: %s\n", route.c_str(), answer.c_str());

  String panel = (transcript.length() > 0 ? ("You: " + transcript + "\n\n") : String("")) + answer;
  drawStatusScreen("Jelly [" + route + "]", panel, ST77XX_GREEN);

  if (ttsPcmUrl.length() > 0) {
    playPcmFromUrl(ttsPcmUrl);
  }
  if (framesUrl.length() > 0) {
    playVideoFromUrl(framesUrl);
  }
}

void sendTextQuery(const String &question, bool wantTts = true) {
  if (!ensureWiFi()) return;
  if (baseUrl.length() == 0) {
    Serial.println("[API] Missing server URL. Send: SET_URL <https://... or http://...>");
    drawStatusScreen("Missing URL", "Send over Serial:\nSET_URL http://...", ST77XX_YELLOW);
    return;
  }

  drawStatusScreen("Thinking...", question, ST77XX_CYAN);
  WiFiClient plainClient;
  WiFiClientSecure tlsClient;
  HTTPClient http;
  http.setTimeout(45000);
  if (!beginHttpUrl(http, plainClient, tlsClient, baseUrl + "/v1/chat")) return;
  http.addHeader("Content-Type", "application/json");

  JsonDocument req;
  req["session_id"] = "esp32-s3-1";
  req["message"]    = question;
  req["want_tts"]   = wantTts;
  String payload;
  serializeJson(req, payload);

  int code = http.POST(payload);
  String resp = http.getString();
  http.end();

  if (code == 200) {
    handleJellyResponse(resp, false);
  } else {
    Serial.printf("[API] /v1/chat HTTP %d: %s\n", code, resp.c_str());
    drawStatusScreen("Server Error", "HTTP " + String(code), ST77XX_RED);
  }
}

void recordAndSendVoice() {
  if (!micReady || !recBuf) {
    Serial.println("[MIC] I2S Mic not initialized.");
    return;
  }
  if (!ensureWiFi() || baseUrl.length() == 0) return;

  Serial.println("[MIC] Listening (release BOOT to send)...");
  drawStatusScreen("Listening...", "Speak now...\nRelease BOOT to send", ST77XX_YELLOW);

  size_t recorded = 0;
  uint32_t t0 = millis();
  while (digitalRead(BTN_PTT) == LOW && recorded < MAX_REC_BYTES) {
    size_t toRead = min((size_t)1024, MAX_REC_BYTES - recorded);
    size_t got = i2sMic.readBytes((char *)(recBuf + recorded), toRead);
    recorded += got;
    if (got == 0) delay(2);
  }
  uint32_t durMs = millis() - t0;
  Serial.printf("[MIC] Captured %u bytes (%u ms)\n", (unsigned)recorded, (unsigned)durMs);

  if (recorded < (AUDIO_SAMPLE_RATE * 2 / 3)) { // < 0.33s click
    drawStatusScreen("Jelly Ready", "Hold BOOT while speaking!", ST77XX_CYAN);
    return;
  }

  drawStatusScreen("Thinking...", "Sending voice (" + String(durMs / 1000.0, 1) + "s)...", ST77XX_CYAN);
  WiFiClient plainClient;
  WiFiClientSecure tlsClient;
  HTTPClient http;
  http.setTimeout(60000);
  String url = baseUrl + "/v1/voice?sample_rate=" + String(AUDIO_SAMPLE_RATE) + "&tts=1";
  if (!beginHttpUrl(http, plainClient, tlsClient, url)) return;
  http.addHeader("Content-Type", "application/octet-stream");

  int code = http.POST(recBuf, recorded);
  String resp = http.getString();
  http.end();

  if (code == 200) {
    handleJellyResponse(resp, true);
  } else {
    Serial.printf("[VOICE] HTTP %d: %s\n", code, resp.c_str());
    drawStatusScreen("Voice Error", "HTTP " + String(code), ST77XX_RED);
  }
}

// ── Serial Command Handler ────────────────────────────────────────────────
void handleSerialLine(String line) {
  line.trim();
  if (line.length() == 0) return;

  if (line.startsWith("SET_WIFI ")) {
    String rest = line.substring(9);
    int sep = rest.indexOf('|');
    if (sep > 0) {
      String s = rest.substring(0, sep);
      String p = rest.substring(sep + 1);
      s.trim();
      saveConfig(s, p, baseUrl);
      WiFi.disconnect(true);
      ensureWiFi();
    } else {
      Serial.println("Usage: SET_WIFI <ssid>|<password>");
    }
  } else if (line.startsWith("SET_URL ")) {
    String u = line.substring(8);
    u.trim();
    saveConfig("", wifiPass, u);
    Serial.printf("[CFG] Server URL saved: %s\n", baseUrl.c_str());
    drawStatusScreen("URL Saved", baseUrl + "\nHold BOOT to talk!", ST77XX_GREEN);
  } else if (line.startsWith("ASK ")) {
    sendTextQuery(line.substring(4), true);
  } else if (line.startsWith("VIDEO ")) {
    sendTextQuery("play video " + line.substring(6), true);
  } else if (line == "STATUS") {
    Serial.printf("SSID=%s | WIFI=%s | URL=%s | PSRAM=%d | FREE_PSRAM=%u\n",
                  wifiSsid.c_str(),
                  WiFi.status() == WL_CONNECTED ? WiFi.localIP().toString().c_str() : "DISCONNECTED",
                  baseUrl.c_str(),
                  psramFound() ? 1 : 0,
                  (unsigned)ESP.getFreePsram());
  } else if (line == "HELP") {
    Serial.println("Commands: SET_WIFI <ssid>|<pass> | SET_URL <url> | ASK <text> | VIDEO <url|topic> | STATUS");
  } else {
    sendTextQuery(line, true);
  }
}

// ── Setup & Loop ──────────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  delay(400);
  Serial.println("\n=== JELLY ESP32-S3 VOICE + VIDEO CLIENT ===");

  pinMode(BTN_PTT, INPUT_PULLUP);
  pinMode(TFT_BL, OUTPUT);
  digitalWrite(TFT_BL, HIGH);

  // Allocate PSRAM buffers
  if (psramFound()) {
    recBuf = (uint8_t *)ps_malloc(MAX_REC_BYTES);
    jpgBuf = (uint8_t *)ps_malloc(MAX_JPG_FRAME_LEN);
  } else {
    recBuf = (uint8_t *)malloc(64000);
    jpgBuf = (uint8_t *)malloc(32768);
  }

  // Init 1.8" ST7735 TFT (160x128)
  tftSPI.begin(TFT_SCK, -1, TFT_MOSI, TFT_CS);
  tft.initR(INITR_BLACKTAB);
  tft.setRotation(1);
  tft.fillScreen(ST77XX_BLACK);
  TJpgDec.setJpgScale(1);
  TJpgDec.setCallback(tftJpgCallback);
  tftReady = true;
  drawStatusScreen("Jelly AI Boot", "Initializing audio & WiFi...", ST77XX_CYAN);

  // Init INMP441 I2S Mic (Port 0)
  i2sMic.setPort(I2S_NUM_0);
  i2sMic.setPins(MIC_SCK, MIC_WS, -1, MIC_SD);
  micReady = i2sMic.begin(I2S_MODE_STD, AUDIO_SAMPLE_RATE, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT);
  if (micReady) {
    i2sMic.configureRX(AUDIO_SAMPLE_RATE, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO, I2S_RX_TRANSFORM_32_TO_16);
  }
  Serial.printf("[MIC] init=%d\n", micReady ? 1 : 0);

  // Init MAX98357A I2S Amp (Port 1)
  i2sSpk.setPort(I2S_NUM_1);
  i2sSpk.setPins(SPK_BCLK, SPK_LRC, SPK_DIN, -1);
  spkReady = i2sSpk.begin(I2S_MODE_STD, AUDIO_SAMPLE_RATE, I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO);
  Serial.printf("[SPK] init=%d\n", spkReady ? 1 : 0);

  loadConfig();
  ensureWiFi();
  Serial.println("Type HELP for Serial commands, or hold BOOT (GPIO 0) to talk.");
}

void loop() {
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    handleSerialLine(cmd);
  }
  if (digitalRead(BTN_PTT) == LOW) {
    delay(25);
    if (digitalRead(BTN_PTT) == LOW) {
      recordAndSendVoice();
      while (digitalRead(BTN_PTT) == LOW) delay(10);
    }
  }
  delay(15);
}
