/*
 * Jelly AI - OceanLabz ESP32-S3 AI Starter Kit Firmware (Animated Avatar Edition)
 * -------------------------------------------------------------------------------
 * Hardware (OceanLabz ESP32-S3 AI Expansion Board + Camera + 1.8" ST7735 TFT):
 *   - INMP441 I2S Mic     : SCK=GPIO 2, WS=GPIO 1, SD=GPIO 42 (L/R -> GND)
 *   - MAX98357A I2S Amp   : BCLK=GPIO 14, LRC=GPIO 46, DIN=GPIO 41 (VIN -> 5V)
 *   - 1.8" ST7735 TFT SPI : BL=GPIO 19, SCK=GPIO 45, MOSI=GPIO 21,
 *                           DC=GPIO 47, CS=GPIO 3, RST=GPIO 20
 *   - Push-to-Talk Button : BOOT button (GPIO 0, active LOW)
 *
 * Features:
 *   1. Portrait 128x160 animated Jelly mascot: Idle blink loop, Listening glow,
 *      Thinking gaze, and RMS-driven real-time mouth lip-sync while speaking
 *   2. Hold BOOT (GPIO 0) to speak -> 16 kHz PCM in PSRAM -> POST /v1/voice -> Voice #4 TTS
 *   3. Ask Jelly to open a link / play a video -> switches TFT to 160x128 landscape and
 *      streams live video frames from /v1/video/frames directly onto the 1.8" display
 *   4. USB Serial config & test commands:
 *        SET_WIFI <ssid>|<password>
 *        SET_URL <https://raspberrypi-1.tailc8c1f6.ts.net or http://ip:8000>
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

#include "jelly_frames.h"

// ── OceanLabz ESP32-S3 Pin Map ────────────────────────────────────────────
#define MIC_SCK   2
#define MIC_WS    1
#define MIC_SD   42

#define SPK_BCLK 14
#define SPK_LRC  46
#define SPK_DIN  41

#define TFT_BL   19
#define TFT_SCK  45
#define TFT_MOSI 21
#define TFT_DC   47
#define TFT_CS    3
#define TFT_RST  20

#define BTN_PTT   0

static constexpr char     DEFAULT_BASE_URL[] = "https://raspberrypi-1.tailc8c1f6.ts.net";
static constexpr uint32_t AUDIO_SAMPLE_RATE  = 16000;
static constexpr size_t   MAX_REC_SECONDS    = 8;
static constexpr size_t   MAX_REC_BYTES      = AUDIO_SAMPLE_RATE * 2 * MAX_REC_SECONDS;
static constexpr size_t   MAX_JPG_FRAME_LEN  = 65536;

// ── Globals ───────────────────────────────────────────────────────────────
SPIClass tftSPI(FSPI);
Adafruit_ST7735 tft(&tftSPI, TFT_CS, TFT_DC, TFT_RST);
I2SClass i2sMic;
I2SClass i2sSpk;
Preferences prefs;

String wifiSsid = "";
String wifiPass = "";
String baseUrl  = DEFAULT_BASE_URL;

uint8_t *recBuf   = nullptr;
uint8_t *jpgBuf   = nullptr;
bool     micReady    = false;
bool     spkReady    = false;
bool     tftReady    = false;
bool     piAudioMode = true; // Default: Pi Bluetooth speaker + ESP32 TFT lip-sync

enum AvatarState {
  AVATAR_IDLE = 0,
  AVATAR_HALF = 1,
  AVATAR_BLINK = 2,
  AVATAR_LISTEN = 3,
  AVATAR_THINK = 4,
  AVATAR_SMID = 5,
  AVATAR_SPEAK = 6
};

AvatarState currentDrawnFrame = (AvatarState)-1;
uint32_t    lastBlinkCycleMs  = 0;

// ── Display Helpers ───────────────────────────────────────────────────────
bool tftJpgCallback(int16_t x, int16_t y, uint16_t w, uint16_t h, uint16_t *bitmap) {
  if (y >= tft.height()) return false;
  tft.drawRGBBitmap(x, y, bitmap, w, h);
  return true;
}

void drawStatusBar(const String &label, uint16_t dotColor) {
  if (!tftReady) return;
  int h = tft.height();
  int w = tft.width();
  tft.fillRect(0, h - 18, w, 18, 0x0842);
  tft.fillCircle(8, h - 9, 3, dotColor);
  tft.setTextWrap(false);
  tft.setTextSize(1);
  tft.setTextColor(ST77XX_WHITE);
  tft.setCursor(16, h - 12);
  tft.print(label.substring(0, 18));
}

void showAvatar(AvatarState st, const String &badgeText, uint16_t badgeColor, bool forceRedraw = false) {
  if (!tftReady) return;
  if (!forceRedraw && st == currentDrawnFrame) return;

  tft.setRotation(0); // 128x160 portrait
  const uint8_t *ptr = FRAME_IDLE;
  size_t len = FRAME_IDLE_LEN;
  switch (st) {
    case AVATAR_HALF:   ptr = FRAME_HALF;   len = FRAME_HALF_LEN;   break;
    case AVATAR_BLINK:  ptr = FRAME_BLINK;  len = FRAME_BLINK_LEN;  break;
    case AVATAR_LISTEN: ptr = FRAME_LISTEN; len = FRAME_LISTEN_LEN; break;
    case AVATAR_THINK:  ptr = FRAME_THINK;  len = FRAME_THINK_LEN;  break;
    case AVATAR_SMID:   ptr = FRAME_SMID;   len = FRAME_SMID_LEN;   break;
    case AVATAR_SPEAK:  ptr = FRAME_SPEAK;  len = FRAME_SPEAK_LEN;  break;
    default:            ptr = FRAME_IDLE;   len = FRAME_IDLE_LEN;   break;
  }
  TJpgDec.drawJpg(0, 0, ptr, len);
  currentDrawnFrame = st;
  if (badgeText.length() > 0) {
    drawStatusBar(badgeText, badgeColor);
  }
}

void drawNoticeOverlay(const String &title, const String &body, uint16_t color) {
  if (!tftReady) return;
  tft.setRotation(0);
  tft.fillScreen(ST77XX_BLACK);
  tft.fillRect(0, 0, 128, 18, 0x000F);
  tft.setTextWrap(false);
  tft.setTextSize(1);
  tft.setTextColor(color);
  tft.setCursor(4, 5);
  tft.print(title.substring(0, 20));
  tft.setTextWrap(true);
  tft.setTextColor(ST77XX_WHITE);
  tft.setCursor(4, 24);
  tft.print(body.substring(0, 160));
}

// ── Config & Wi-Fi ────────────────────────────────────────────────────────
void loadConfig() {
  prefs.begin("jelly", true);
  wifiSsid    = prefs.getString("ssid", "");
  wifiPass    = prefs.getString("pass", "");
  baseUrl     = prefs.getString("url", DEFAULT_BASE_URL);
  piAudioMode = prefs.getBool("pi_audio", true);
  prefs.end();
  baseUrl.trim();
  if (baseUrl.length() == 0) baseUrl = DEFAULT_BASE_URL;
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
    showAvatar(AVATAR_IDLE, "SET_WIFI via USB", ST77XX_YELLOW, true);
    return false;
  }
  Serial.printf("[WIFI] Connecting to %s...\n", wifiSsid.c_str());
  showAvatar(AVATAR_THINK, "WiFi Connecting...", ST77XX_YELLOW, true);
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
    showAvatar(AVATAR_IDLE, "JELLY READY", ST77XX_GREEN, true);
    return true;
  }
  Serial.println("[WIFI] Connection failed.");
  showAvatar(AVATAR_IDLE, "WIFI FAILED", ST77XX_RED, true);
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

// ── Audio Playback + Real-Time Mouth Lip-Sync (MAX98357A) ─────────────────
uint32_t chunkAbsMean(const uint8_t *pcmBytes, size_t nBytes) {
  size_t samples = nBytes / 2;
  if (samples == 0) return 0;
  uint64_t sum = 0;
  const int16_t *s = (const int16_t *)pcmBytes;
  for (size_t i = 0; i < samples; i++) {
    int32_t v = s[i];
    sum += (v < 0 ? -v : v);
  }
  return (uint32_t)(sum / samples);
}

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
  uint32_t lastLipMs = 0;

  showAvatar(AVATAR_SMID, "SPEAKING...", 0xF81F, true);

  while (http.connected() && (total < 0 || readTotal < total)) {
    if (digitalRead(BTN_PTT) == LOW) break;
    size_t avail = stream->available();
    if (avail > 0) {
      size_t toRead = min(avail, sizeof(buf));
      int n = stream->readBytes(buf, toRead);
      if (n > 0) {
        i2sSpk.write(buf, n);
        readTotal += n;

        uint32_t now = millis();
        if (now - lastLipMs >= 85) { // ~12 Hz lip-sync cadence
          uint32_t amp = chunkAbsMean(buf, n);
          AvatarState target = AVATAR_IDLE;
          if (amp > 2200) target = AVATAR_SPEAK;
          else if (amp > 700) target = AVATAR_SMID;
          showAvatar(target, "SPEAKING...", 0xF81F);
          lastLipMs = now;
        }
      }
    } else {
      delay(2);
    }
  }
  http.end();
  showAvatar(AVATAR_IDLE, "JELLY READY", ST77XX_GREEN, true);
}

// ── Video Frame Stream Player (Landscape 160x128 ST7735) ──────────────────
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
  showAvatar(AVATAR_THINK, "LOADING VIDEO...", ST77XX_MAGENTA, true);

  WiFiClient plainClient;
  WiFiClientSecure tlsClient;
  HTTPClient http;
  http.setTimeout(30000);
  if (!beginHttpUrl(http, plainClient, tlsClient, fullUrl)) return;

  int code = http.GET();
  if (code != 200) {
    Serial.printf("[VIDEO] HTTP %d\n", code);
    showAvatar(AVATAR_IDLE, "VIDEO ERR " + String(code), ST77XX_RED, true);
    http.end();
    return;
  }

  tft.setRotation(1); // Landscape 160x128 for widescreen video frames
  tft.fillScreen(ST77XX_BLACK);
  WiFiClient *stream = http.getStreamPtr();
  uint32_t framesRendered = 0;

  while (http.connected()) {
    uint8_t hdr[4];
    if (!readExactBytes(stream, hdr, 4, 12000)) break;
    uint32_t frameLen = (uint32_t)hdr[0] | ((uint32_t)hdr[1] << 8) | ((uint32_t)hdr[2] << 16) | ((uint32_t)hdr[3] << 24);
    if (frameLen == 0 || frameLen > MAX_JPG_FRAME_LEN) break;
    if (!readExactBytes(stream, jpgBuf, frameLen, 8000)) break;
    TJpgDec.drawJpg(0, 0, jpgBuf, frameLen);
    framesRendered++;
  }

  http.end();
  Serial.printf("[VIDEO] Rendered %u frames.\n", framesRendered);
  showAvatar(AVATAR_IDLE, "JELLY READY", ST77XX_GREEN, true);
}

// ── Pi Bluetooth Playback + Synchronized ESP32 TFT Lip-Sync ───────────────
bool playPiSpeakerWithLipSync(const String &piPlayPath) {
  if (piPlayPath.length() == 0 || baseUrl.length() == 0) return false;
  String fullUrl = makeFullUrl(piPlayPath);
  WiFiClient plainClient;
  WiFiClientSecure tlsClient;
  HTTPClient http;
  http.setTimeout(15000);
  if (!beginHttpUrl(http, plainClient, tlsClient, fullUrl)) return false;

  int code = http.GET();
  String body = http.getString();
  http.end();
  if (code != 200) {
    Serial.printf("[PI_AUDIO] HTTP %d\n", code);
    return false;
  }

  JsonDocument doc;
  if (deserializeJson(doc, body)) return false;
  bool started = doc["playing_on_pi"] | false;
  int fps      = doc["fps"] | 12;
  String lips  = doc["lips"] | "";
  if (!started || lips.length() == 0) return false;

  uint32_t frameMs = (uint32_t)max(40, 1000 / max(4, fps));
  Serial.printf("[PI_AUDIO] Playing on Pi BT speaker (%d frames @ %d fps)...\n", lips.length(), fps);
  uint32_t tStart = millis();
  for (size_t i = 0; i < lips.length(); i++) {
    if (digitalRead(BTN_PTT) == LOW) break;
    char c = lips.charAt(i);
    AvatarState target = AVATAR_IDLE;
    if (c == '2') target = AVATAR_SPEAK;
    else if (c == '1') target = AVATAR_SMID;
    showAvatar(target, "SPEAKING (BT)...", 0xF81F);
    uint32_t nextMs = tStart + (uint32_t)((i + 1) * frameMs);
    while ((int32_t)(nextMs - millis()) > 0) {
      if (digitalRead(BTN_PTT) == LOW) break;
      delay(5);
    }
  }
  showAvatar(AVATAR_IDLE, "JELLY READY", ST77XX_GREEN, true);
  return true;
}

// ── Handle JSON Response from /v1/chat or /v1/voice ───────────────────────
void handleJellyResponse(const String &jsonBody, bool isVoiceResponse) {
  JsonDocument doc;
  DeserializationError err = deserializeJson(doc, jsonBody);
  if (err) {
    Serial.printf("[JSON] Parse error: %s\n", err.c_str());
    drawNoticeOverlay("JSON Error", jsonBody, ST77XX_RED);
    delay(1500);
    showAvatar(AVATAR_IDLE, "JELLY READY", ST77XX_GREEN, true);
    return;
  }

  String transcript   = doc["transcript"] | "";
  String answer       = doc["answer"] | "";
  String route        = doc["route"] | "UNKNOWN";
  String ttsPcmUrl    = doc["tts_pcm_url"] | "";
  String ttsPiPlayUrl = doc["tts_pi_play_url"] | "";
  String framesUrl    = doc["video_frames_url"] | "";

  if (isVoiceResponse && transcript.length() > 0) {
    Serial.printf("[YOU]: %s\n", transcript.c_str());
  }
  Serial.printf("[JELLY (%s)]: %s\n", route.c_str(), answer.c_str());

  bool played = false;
  if (piAudioMode && ttsPiPlayUrl.length() > 0) {
    played = playPiSpeakerWithLipSync(ttsPiPlayUrl);
  }
  if (!played && ttsPcmUrl.length() > 0) {
    playPcmFromUrl(ttsPcmUrl);
    played = true;
  }
  if (!played) {
    showAvatar(AVATAR_IDLE, route, ST77XX_GREEN, true);
  }
  if (framesUrl.length() > 0) {
    playVideoFromUrl(framesUrl);
  }
}

void sendTextQuery(const String &question, bool wantTts = true) {
  if (!ensureWiFi()) return;
  showAvatar(AVATAR_THINK, "THINKING...", ST77XX_YELLOW, true);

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
    showAvatar(AVATAR_IDLE, "ERR HTTP " + String(code), ST77XX_RED, true);
  }
}

void recordAndSendVoice() {
  if (!micReady || !recBuf) {
    Serial.println("[MIC] I2S Mic not initialized.");
    return;
  }
  if (!ensureWiFi()) return;

  Serial.println("[MIC] Listening (release BOOT to send)...");
  showAvatar(AVATAR_LISTEN, "LISTENING...", ST77XX_CYAN, true);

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

  if (recorded < (AUDIO_SAMPLE_RATE * 2 / 3)) {
    showAvatar(AVATAR_IDLE, "HOLD BOOT TO TALK", ST77XX_CYAN, true);
    return;
  }

  showAvatar(AVATAR_THINK, "THINKING...", ST77XX_YELLOW, true);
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
    showAvatar(AVATAR_IDLE, "VOICE ERR " + String(code), ST77XX_RED, true);
  }
}

// ── Idle Eye-Blink Scheduler ──────────────────────────────────────────────
void updateIdleBlink() {
  uint32_t elapsed = (millis() - lastBlinkCycleMs) % 3000;
  AvatarState target = AVATAR_IDLE;
  if (elapsed >= 2200 && elapsed < 2260) target = AVATAR_HALF;
  else if (elapsed >= 2260 && elapsed < 2380) target = AVATAR_BLINK;
  else if (elapsed >= 2380 && elapsed < 2440) target = AVATAR_HALF;

  if (target != currentDrawnFrame) {
    String label = (WiFi.status() == WL_CONNECTED) ? "JELLY READY" : "SET_WIFI via USB";
    uint16_t col = (WiFi.status() == WL_CONNECTED) ? ST77XX_GREEN : ST77XX_YELLOW;
    showAvatar(target, label, col);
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
    showAvatar(AVATAR_IDLE, "URL SAVED", ST77XX_GREEN, true);
  } else if (line.startsWith("ASK ")) {
    sendTextQuery(line.substring(4), true);
  } else if (line.startsWith("VIDEO ")) {
    sendTextQuery("play video " + line.substring(6), true);
  } else if (line == "AUDIO_PI") {
    prefs.begin("jelly", false); prefs.putBool("pi_audio", true); prefs.end();
    piAudioMode = true;
    Serial.println("[CFG] Audio output: Raspberry Pi Bluetooth + ESP32 TFT lip-sync");
  } else if (line == "AUDIO_ESP") {
    prefs.begin("jelly", false); prefs.putBool("pi_audio", false); prefs.end();
    piAudioMode = false;
    Serial.println("[CFG] Audio output: ESP32 MAX98357A speaker");
  } else if (line == "STATUS") {
    Serial.printf("SSID=%s | WIFI=%s | AUDIO=%s | URL=%s | PSRAM=%d | FREE_PSRAM=%u\n",
                  wifiSsid.c_str(),
                  WiFi.status() == WL_CONNECTED ? WiFi.localIP().toString().c_str() : "DISCONNECTED",
                  piAudioMode ? "PI_BT" : "ESP32_SPK",
                  baseUrl.c_str(),
                  psramFound() ? 1 : 0,
                  (unsigned)ESP.getFreePsram());
  } else if (line == "HELP") {
    Serial.println("Commands: SET_WIFI <ssid>|<pass> | SET_URL <url> | AUDIO_PI | AUDIO_ESP | ASK <text> | VIDEO <url|topic> | STATUS");
  } else {
    sendTextQuery(line, true);
  }
}

// ── Setup & Loop ──────────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  delay(400);
  Serial.println("\n=== JELLY ESP32-S3 ANIMATED VOICE + VIDEO CLIENT ===");

  pinMode(BTN_PTT, INPUT_PULLUP);
  pinMode(TFT_BL, OUTPUT);
  digitalWrite(TFT_BL, HIGH);

  if (psramFound()) {
    recBuf = (uint8_t *)ps_malloc(MAX_REC_BYTES);
    jpgBuf = (uint8_t *)ps_malloc(MAX_JPG_FRAME_LEN);
  } else {
    recBuf = (uint8_t *)malloc(64000);
    jpgBuf = (uint8_t *)malloc(32768);
  }

  tftSPI.begin(TFT_SCK, -1, TFT_MOSI, TFT_CS);
  tft.initR(INITR_BLACKTAB);
  tft.setSPISpeed(27000000);
  tft.setRotation(0); // Portrait 128x160 for Jelly avatar
  tft.fillScreen(ST77XX_BLACK);
  TJpgDec.setJpgScale(1);
  TJpgDec.setCallback(tftJpgCallback);
  tftReady = true;

  showAvatar(AVATAR_IDLE, "BOOTING...", ST77XX_CYAN, true);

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
  lastBlinkCycleMs = millis();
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
      lastBlinkCycleMs = millis();
    }
  } else {
    updateIdleBlink();
  }
  delay(20);
}
