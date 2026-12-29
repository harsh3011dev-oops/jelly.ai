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
#include <ArduinoOTA.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ST7735.h>
#include <ESP_I2S.h>
#include <HTTPClient.h>
#include <Preferences.h>
#include <SPI.h>
#include <TJpg_Decoder.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include "esp_camera.h"

#include "jelly_frames.h"

// ── OceanLabz / Freenove ESP32-S3 OV2640 Camera Pin Map (disjoint from I2S/TFT) ──
#define CAM_PWDN   -1
#define CAM_RESET  -1
#define CAM_XCLK   15
#define CAM_SIOD    4
#define CAM_SIOC    5
#define CAM_Y9     16
#define CAM_Y8     17
#define CAM_Y7     18
#define CAM_Y6     12
#define CAM_Y5     10
#define CAM_Y4      8
#define CAM_Y3      9
#define CAM_Y2     11
#define CAM_VSYNC   6
#define CAM_HREF    7
#define CAM_PCLK   13

bool cameraReady = false;
bool cameraStreamEnabled = true;
volatile bool voiceBusy = false; // Pause camera upload during voice/thinking so Wi-Fi never stalls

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
static constexpr char     DEFAULT_CAM_LAN_URL[] = "http://10.42.0.49:8000/v1/camera/frame";
static constexpr uint32_t AUDIO_SAMPLE_RATE  = 16000;
static constexpr size_t   MAX_REC_SECONDS    = 8;
static constexpr size_t   MAX_REC_BYTES      = AUDIO_SAMPLE_RATE * 2 * MAX_REC_SECONDS;
static constexpr size_t   PREROLL_BYTES      = AUDIO_SAMPLE_RATE * 2 * 2 / 5; // 0.4s pre-roll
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
String camUrl   = DEFAULT_CAM_LAN_URL;

uint8_t *recBuf     = nullptr;
uint8_t *preRollBuf = nullptr;
size_t   preRollPos = 0;
bool     preRollFull = false;
uint8_t *jpgBuf     = nullptr;
bool     micReady    = false;
bool     spkReady    = false;
bool     tftReady    = false;
bool     piAudioMode = true; // Default: Pi Bluetooth speaker + ESP32 TFT lip-sync
bool     alwaysListen = true; // Default: hands-free VAD without holding BOOT
uint32_t vadThreshold = 650;
uint8_t  vadSpeechStreak = 0;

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

struct MediaStopMic {
  bool     capturing    = false;
  size_t   recorded     = 0;
  uint32_t tStartMs     = 0;
  uint32_t lastVoiceMs  = 0;
  uint32_t activeChunks = 0;
  uint32_t peakAmp      = 0;
  uint8_t  streak       = 0;
  bool     readyToSend  = false;
  uint32_t lastPollMs   = 0;
  uint64_t floorSum     = 0;
  uint32_t floorCount   = 0;
  uint32_t mediaFloor   = 0;
};

void drainMicBuffer(uint32_t ms = 260);
void resetMicAndReady(const String &badge = "");
void pushPreRoll(const uint8_t *data, size_t n);
size_t copyPreRollToRecBuf();
void pollMediaStopMic(MediaStopMic &mm, bool warmup);
bool checkJellyStopItWithPi(size_t recordedBytes);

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
  tft.drawFastHLine(0, h - 19, w, dotColor);
  tft.fillRect(0, h - 18, w, 18, 0x0842);
  tft.fillCircle(8, h - 9, 3, dotColor);
  tft.setTextWrap(false);
  tft.setTextSize(1);
  tft.setTextColor(ST77XX_WHITE);
  tft.setCursor(16, h - 12);
  tft.print(label.substring(0, 23));
}

void showAvatar(AvatarState st, const String &badgeText, uint16_t badgeColor, bool forceRedraw = false) {
  if (!tftReady) return;
  if (!forceRedraw && st == currentDrawnFrame) return;

  tft.setRotation(1); // Landscape 160x128 upright on OceanLabz Expansion PCB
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
  tft.setRotation(1);
  tft.fillScreen(ST77XX_BLACK);
  tft.fillRect(0, 0, 160, 18, 0x000F);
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
static const char *DEFAULT_WIFI_SSID = "wifi spark 2";
static const char *DEFAULT_WIFI_PASS = "1122334455";

void loadConfig() {
  prefs.begin("jelly", true);
  wifiSsid     = prefs.getString("ssid", DEFAULT_WIFI_SSID);
  wifiPass     = prefs.getString("pass", DEFAULT_WIFI_PASS);
  baseUrl      = prefs.getString("url", DEFAULT_BASE_URL);
  piAudioMode  = prefs.getBool("pi_audio", true);
  alwaysListen = prefs.getBool("vad", true);
  prefs.end();
  wifiSsid.trim();
  if (wifiSsid.length() == 0) {
    wifiSsid = DEFAULT_WIFI_SSID;
    wifiPass = DEFAULT_WIFI_PASS;
  }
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
  WiFi.setAutoReconnect(true);
  WiFi.persistent(true);
  WiFi.begin(wifiSsid.c_str(), wifiPass.c_str());
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - t0) < timeoutMs) {
    delay(250);
    Serial.print(".");
  }
  Serial.println();
  if (WiFi.status() == WL_CONNECTED) {
    WiFi.setSleep(false); // Eliminate modem-sleep latency spikes during live 12fps video streaming
    Serial.printf("[WIFI] Connected! IP=%s\n", WiFi.localIP().toString().c_str());
    ArduinoOTA.setHostname("jelly-esp32");
    ArduinoOTA.onStart([]() {
      showAvatar(AVATAR_THINK, "WIFI OTA UPDATE...", ST77XX_MAGENTA, true);
    });
    ArduinoOTA.onEnd([]() {
      showAvatar(AVATAR_IDLE, "OTA DONE! REBOOT", ST77XX_GREEN, true);
    });
    ArduinoOTA.begin();
    Serial.printf("[OTA] Wireless flash ready at %s:3232\n", WiFi.localIP().toString().c_str());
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
  int64_t dcSum = 0;
  const int16_t *s = (const int16_t *)pcmBytes;
  for (size_t i = 0; i < samples; i++) {
    dcSum += s[i];
  }
  int32_t dc = (int32_t)(dcSum / (int64_t)samples);
  uint64_t acSum = 0;
  for (size_t i = 0; i < samples; i++) {
    int32_t v = s[i] - dc;
    acSum += (v < 0 ? -v : v);
  }
  return (uint32_t)(acSum / samples);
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
bool readExactBytes(WiFiClient *stream, uint8_t *dst, size_t targetLen, uint32_t timeoutMs = 12000) {
  size_t got = 0;
  uint32_t t0 = millis();
  while (got < targetLen) {
    if (digitalRead(BTN_PTT) == LOW) return false;
    while (Serial.available()) {
      int ch = Serial.read();
      if (ch == 's' || ch == 'S' || ch == 'q' || ch == 'Q') return false;
    }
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
    delay(1);
  }
  return true;
}

bool playPiSpeakerWithLipSync(const String &piPlayPath);

void pollMediaStopMic(MediaStopMic &mm, bool warmup) {
  if (!alwaysListen || !micReady || !recBuf || mm.readyToSend) return;
  uint32_t nowMs = millis();
  if (!mm.capturing && (uint32_t)(nowMs - mm.lastPollMs) < 10) return;
  mm.lastPollMs = nowMs;

  i2s_chan_handle_t rxChan = i2sMic.rxChan();
  if (!rxChan) return;

  static uint32_t raw32[240];
  static int16_t  pcm16[240];

  // Drain ALL ready DMA descriptors (up to 8 x 15ms = 120ms) so zero audio is dropped between 12fps video frames!
  for (int b = 0; b < 8 && !mm.readyToSend; b++) {
    size_t bytesRead = 0;
    if (i2s_channel_read(rxChan, raw32, sizeof(raw32), &bytesRead, 0) != ESP_OK || bytesRead < 4) {
      break;
    }
    size_t samples = min((size_t)(bytesRead / 4), (size_t)240);
    for (size_t i = 0; i < samples; i++) {
      pcm16[i] = (int16_t)(raw32[i] >> 16);
    }
    const uint8_t *chunk = (const uint8_t *)pcm16;
    size_t got = samples * sizeof(int16_t);
    uint32_t amp = chunkAbsMean(chunk, got);

    if (warmup) {
      pushPreRoll(chunk, got);
      mm.floorSum += amp;
      mm.floorCount++;
      mm.mediaFloor = (uint32_t)(mm.floorSum / mm.floorCount);
      continue;
    }

    uint32_t baseGate = max((uint32_t)900, (uint32_t)(vadThreshold * 11 / 10));
    uint32_t floorEst = mm.mediaFloor > 0 ? mm.mediaFloor : (vadThreshold / 2);
    uint32_t dynGate  = (uint32_t)(floorEst * 15 / 10 + 300);
    uint32_t triggerThresh = min((uint32_t)2200, max(baseGate, dynGate));

    if (!mm.capturing) {
      pushPreRoll(chunk, got);
      if (amp < triggerThresh) {
        mm.mediaFloor = mm.mediaFloor ? ((mm.mediaFloor * 31 + amp) / 32) : amp;
        mm.streak = 0;
      } else {
        mm.streak++;
      }
      if (mm.streak >= 5) {
        mm.capturing    = true;
        mm.recorded     = copyPreRollToRecBuf();
        mm.tStartMs     = millis();
        mm.lastVoiceMs  = mm.tStartMs;
        mm.activeChunks = 1;
        mm.peakAmp      = amp;
        if (tftReady) tft.drawFastHLine(0, 0, 160, ST77XX_CYAN);
        Serial.printf("[MEDIA_STOP] Hearing voice (amp=%u >= %u)...\n", (unsigned)amp, (unsigned)triggerThresh);
      }
      continue;
    }

    size_t capLimit = min(MAX_REC_BYTES, (size_t)70400); // up to ~2.2s ("stop it" / "Jelly stop it")
    size_t copyN = min(got, capLimit > mm.recorded ? (capLimit - mm.recorded) : 0);
    if (copyN > 0) {
      memcpy(recBuf + mm.recorded, chunk, copyN);
      mm.recorded += copyN;
    }
    if (amp > mm.peakAmp) mm.peakAmp = amp;
    if (amp >= (uint32_t)(triggerThresh * 80 / 100)) mm.activeChunks++;
    uint32_t silThresh = max((uint32_t)500, (uint32_t)(triggerThresh * 55 / 100));
    if (amp >= silThresh) mm.lastVoiceMs = millis();

    uint32_t durMs = millis() - mm.tStartMs;
    if ((millis() - mm.lastVoiceMs >= 400 && durMs >= 420) || mm.recorded >= capLimit) {
      if (durMs >= 400 && mm.activeChunks >= 4 && mm.peakAmp >= triggerThresh) {
        mm.readyToSend = true;
        Serial.printf("[MEDIA_STOP] Captured %u bytes (%ums) -> checking with Pi...\n",
                      (unsigned)mm.recorded, (unsigned)durMs);
      } else {
        mm.capturing = false;
        mm.recorded  = 0;
        mm.streak    = 0;
      }
    }
  }
}

bool checkJellyStopItWithPi(size_t recordedBytes) {
  if (!recBuf || recordedBytes < (AUDIO_SAMPLE_RATE * 2 * 40 / 100)) return false;
  if (WiFi.status() != WL_CONNECTED) return false;
  WiFiClient pC;
  WiFiClientSecure tC;
  HTTPClient http;
  http.setTimeout(10000);
  http.setReuse(false);
  String url = baseUrl + "/v1/media/stop_check?sample_rate=" + String(AUDIO_SAMPLE_RATE);
  if (!beginHttpUrl(http, pC, tC, url)) return false;
  http.addHeader("Content-Type", "application/octet-stream");
  http.addHeader("Connection", "close");
  int code = http.POST(recBuf, recordedBytes);
  String body = (code == 200) ? http.getString() : "";
  http.end();
  tC.stop();
  pC.stop();
  if (code != 200) return false;
  JsonDocument doc;
  if (deserializeJson(doc, body)) return false;
  bool shouldStop = doc["stop"] | false;
  String txt = doc["transcript"] | "";
  Serial.printf("[MEDIA_STOP] Pi stop=%d transcript='%s'\n", shouldStop ? 1 : 0, txt.c_str());
  return shouldStop;
}

void playVideoFromUrl(const String &framesPath) {
  if (!tftReady || !jpgBuf || framesPath.length() == 0 || baseUrl.length() == 0) return;
  while (Serial.available()) Serial.read(); // Discard trailing CR/LF before playback

  int resumeOffsetSec = 0;
  for (int attempt = 0; attempt < 4; attempt++) {
    String fullUrl = makeFullUrl(framesPath);
    if (fullUrl.indexOf("fps=") < 0) {
      fullUrl += (fullUrl.indexOf('?') >= 0 ? "&fps=12" : "?fps=12");
    }
    if (piAudioMode && fullUrl.indexOf("audio=") < 0 && fullUrl.indexOf("demo=") < 0) {
      fullUrl += "&audio=pi";
    }
    if (resumeOffsetSec > 0 && fullUrl.indexOf("start=") < 0 && fullUrl.indexOf("demo=") < 0) {
      fullUrl += "&start=" + String(resumeOffsetSec);
    }
    Serial.printf("[VIDEO] Streaming frames (say 'Jelly stop it', hold BOOT, or send 'q' to stop): %s\n", fullUrl.c_str());
    showAvatar(AVATAR_THINK, resumeOffsetSec > 0 ? "RESUMING VIDEO..." : "LOADING VIDEO...", ST77XX_MAGENTA, true);

    WiFiClient plainClient;
    WiFiClientSecure tlsClient;
    HTTPClient http;
    http.useHTTP10(true); // Critical: avoid chunked HTTP/1.1 headers corrupting binary frame lengths
    http.setTimeout(30000);
    http.setReuse(false);
    if (!beginHttpUrl(http, plainClient, tlsClient, fullUrl)) return;
    http.addHeader("Connection", "close");

    int code = http.GET();
    if (code != 200) {
      Serial.printf("[VIDEO] HTTP %d\n", code);
      showAvatar(AVATAR_IDLE, "VIDEO ERR " + String(code), ST77XX_RED, true);
      http.end();
      tlsClient.stop();
      plainClient.stop();
      return;
    }

    tft.setRotation(1); // Landscape 160x128 for widescreen video frames
    tft.fillScreen(ST77XX_BLACK);
    WiFiClient *stream = http.getStreamPtr();
    uint32_t framesRendered = 0;
    MediaStopMic mm;
    if (micReady) drainMicBuffer(40);

    while (http.connected() || stream->available()) {
      if (digitalRead(BTN_PTT) == LOW) break;
      uint8_t hdr[4];
      uint32_t hdrTimeout = (framesRendered == 0) ? 20000 : 12000;
      if (!readExactBytes(stream, hdr, 4, hdrTimeout)) break;
      uint32_t frameLen = (uint32_t)hdr[0] | ((uint32_t)hdr[1] << 8) | ((uint32_t)hdr[2] << 16) | ((uint32_t)hdr[3] << 24);
      if (frameLen == 0 || frameLen > MAX_JPG_FRAME_LEN) break;
      if (!readExactBytes(stream, jpgBuf, frameLen, 12000)) break;
      pollMediaStopMic(mm, framesRendered < 20);
      if (mm.readyToSend) break;
      TJpgDec.drawJpg(0, 0, jpgBuf, frameLen);
      framesRendered++;
      pollMediaStopMic(mm, framesRendered < 20);
      if (mm.readyToSend) break;
      if ((framesRendered % 60) == 0) {
        ArduinoOTA.handle();
      }
    }

    http.end();
    tlsClient.stop();
    plainClient.stop();
    Serial.printf("[VIDEO] Rendered %u frames.\n", framesRendered);

    if (mm.readyToSend && mm.recorded > 0) {
      if (!checkJellyStopItWithPi(mm.recorded) && framesPath.indexOf("demo=") < 0) {
        resumeOffsetSec += max(1, (int)(framesRendered / 12));
        continue; // Not "Jelly stop it" -> seamlessly keep playing video
      }
    } else if (framesRendered == 0) {
      showAvatar(AVATAR_IDLE, "VIDEO NO FRAMES", ST77XX_RED, true);
      delay(900);
    }

    if (piAudioMode) {
      playPiSpeakerWithLipSync("/v1/tts/next_question/play_pi?fps=12");
    }
    showAvatar(AVATAR_IDLE, "ASK NEXT QUESTION", ST77XX_GREEN, true);
    return;
  }
}

// ── Pi Bluetooth Playback + Synchronized ESP32 TFT Lip-Sync ───────────────
void playLipString(const String &lips, int fps) {
  if (lips.length() == 0) return;
  uint32_t frameMs = (uint32_t)max(40, 1000 / max(4, fps));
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
}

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

  Serial.printf("[PI_AUDIO] Playing on Pi BT speaker (%d frames @ %d fps)...\n", lips.length(), fps);
  playLipString(lips, fps);
  showAvatar(AVATAR_IDLE, alwaysListen ? "READY (SPEAK)" : "JELLY READY", ST77XX_GREEN, true);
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

  if (route == "STT_EMPTY") {
    showAvatar(AVATAR_IDLE, "READY (SPEAK)", ST77XX_GREEN, true);
    return;
  }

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
    resetMicAndReady("ASK NEXT QUESTION");
  } else {
    drainMicBuffer(220);
    lastBlinkCycleMs = millis();
  }
}

void sendTextQuery(const String &question, bool wantTts = true) {
  if (!ensureWiFi()) return;
  showAvatar(AVATAR_THINK, "THINKING...", ST77XX_YELLOW, true);

  WiFiClient plainClient;
  WiFiClientSecure tlsClient;
  HTTPClient http;
  http.setTimeout(45000);
  http.setReuse(false);
  if (!beginHttpUrl(http, plainClient, tlsClient, baseUrl + "/v1/chat")) {
    resetMicAndReady("CONN ERR - SPEAK");
    return;
  }
  http.addHeader("Content-Type", "application/json");
  http.addHeader("Connection", "close");

  JsonDocument req;
  req["session_id"] = "esp32-s3-1";
  req["message"]    = question;
  req["want_tts"]   = wantTts;
  String payload;
  serializeJson(req, payload);

  int code = http.POST(payload);
  String resp = http.getString();
  http.end();
  tlsClient.stop();
  plainClient.stop();

  if (code == 200) {
    handleJellyResponse(resp, false);
  } else {
    Serial.printf("[API] /v1/chat HTTP %d: %s\n", code, resp.c_str());
    showAvatar(AVATAR_IDLE, "ERR HTTP " + String(code), ST77XX_RED, true);
    delay(700);
    resetMicAndReady("ASK NEXT QUESTION");
  }
}

void drainMicBuffer(uint32_t ms) {
  if (!micReady) return;
  uint8_t dump[512];
  uint32_t t0 = millis();
  while (millis() - t0 < ms) {
    size_t got = i2sMic.readBytes((char *)dump, sizeof(dump));
    if (got == 0) delay(4);
  }
  preRollPos = 0;
  preRollFull = false;
  vadSpeechStreak = 0;
}

void calibrateMicFloor() {
  if (!micReady) return;
  drainMicBuffer(250);
  uint8_t tmp[512];
  uint64_t sum = 0;
  uint32_t count = 0;
  uint32_t t0 = millis();
  while (millis() - t0 < 500) {
    size_t got = i2sMic.readBytes((char *)tmp, sizeof(tmp));
    if (got > 0) {
      sum += chunkAbsMean(tmp, got);
      count++;
    } else {
      delay(4);
    }
  }
  uint32_t ambient = count ? (uint32_t)(sum / count) : 100;
  // Balanced loud-and-clear gate: reject room hiss/fan noise while catching normal clear speech reliably
  vadThreshold = max((uint32_t)650, min((uint32_t)3200, (uint32_t)(ambient * 4.0f + 380)));
  Serial.printf("[VAD] Calibrated AC ambient=%u -> threshold=%u\n", (unsigned)ambient, (unsigned)vadThreshold);
}

void resetMicAndReady(const String &badge) {
  while (digitalRead(BTN_PTT) == LOW) delay(15); // Ignore release after stopping playback/video
  delay(220); // let speaker tail settle so Jelly never hears herself
  drainMicBuffer(300);
  lastBlinkCycleMs = millis();
  currentDrawnFrame = (AvatarState)-1;
  String label = badge.length() > 0 ? badge : (alwaysListen ? "ASK NEXT QUESTION" : "JELLY READY");
  showAvatar(AVATAR_IDLE, label, ST77XX_GREEN, true);
}

void postVoiceBufferAndRespond(size_t recordedBytes) {
  if (recordedBytes < (AUDIO_SAMPLE_RATE * 2 * 40 / 100)) { // < 0.40s
    showAvatar(AVATAR_IDLE, alwaysListen ? "READY (SPEAK)" : "JELLY READY", ST77XX_GREEN, true);
    drainMicBuffer(120);
    return;
  }

  showAvatar(AVATAR_THINK, "THINKING...", ST77XX_YELLOW, true);
  WiFiClient plainClient;
  WiFiClientSecure tlsClient;
  HTTPClient http;
  http.setTimeout(60000);
  http.setReuse(false);

  if (piAudioMode) {
    http.useHTTP10(true);
    String url = baseUrl + "/v1/voice/stream?sample_rate=" + String(AUDIO_SAMPLE_RATE) + "&fps=12";
    if (!beginHttpUrl(http, plainClient, tlsClient, url)) {
      resetMicAndReady("CONN ERR - SPEAK");
      return;
    }
    http.addHeader("Content-Type", "application/octet-stream");
    http.addHeader("Connection", "close");
    int code = http.POST(recBuf, recordedBytes);
    if (code == 200) {
      WiFiClient *stream = http.getStreamPtr();
      String videoFramesUrl = "";
      String musicTitle = "";
      String lineBuf = "";
      String doneRoute = "";
      bool sawDone = false;
      uint32_t lastActivity = millis();
      while ((http.connected() || stream->available()) && !sawDone) {
        if (digitalRead(BTN_PTT) == LOW) break;
        int avail = stream->available();
        if (avail <= 0) {
          if (millis() - lastActivity > 45000) {
            Serial.println("[VOICE_STREAM] Idle timeout reached.");
            break;
          }
          delay(5);
          continue;
        }
        lastActivity = millis();
        while (stream->available() > 0) {
          char ch = (char)stream->read();
          if (ch == '\r') continue;
          if (ch != '\n') {
            if (lineBuf.length() < 4096) lineBuf += ch;
            continue;
          }
          String line = lineBuf;
          lineBuf = "";
          line.trim();
          if (!line.startsWith("{")) continue;

          JsonDocument doc;
          if (deserializeJson(doc, line)) continue;
          String ev = doc["event"] | "";
          if (ev == "transcript") {
            String txt = doc["text"] | "";
            if (txt.length() > 0) {
              Serial.printf("[YOU]: %s\n", txt.c_str());
              showAvatar(AVATAR_THINK, "GOT IT...", ST77XX_CYAN, true);
            }
          } else if (ev == "status") {
            String st = doc["text"] | "WORKING...";
            showAvatar(AVATAR_THINK, st, ST77XX_YELLOW, true);
          } else if (ev == "speak") {
            int fps     = doc["fps"] | 12;
            String lips = doc["lips"] | "";
            String txt  = doc["text"] | "";
            if (txt.length() > 0) Serial.printf("[JELLY SAY]: %s\n", txt.c_str());
            playLipString(lips, fps);
            lastActivity = millis(); // lip-sync playback can exceed several seconds
          } else if (ev == "ready") {
            String rt = doc["text"] | "ASK NEXT QUESTION";
            Serial.println("[JELLY]: Please ask your next question.");
            showAvatar(AVATAR_IDLE, rt, ST77XX_GREEN, true);
          } else if (ev == "video") {
            videoFramesUrl = doc["frames_url"] | "";
          } else if (ev == "music") {
            musicTitle = doc["title"] | "MUSIC";
          } else if (ev == "done") {
            doneRoute = doc["route"] | "";
            if (doneRoute != "STT_EMPTY") {
              Serial.printf("[JELLY DONE (%s)]\n", doneRoute.c_str());
            }
            sawDone = true;
            break;
          }
        }
      }
      http.end();
      tlsClient.stop();
      plainClient.stop();
      if (videoFramesUrl.length() > 0) {
        playVideoFromUrl(videoFramesUrl);
        resetMicAndReady("ASK NEXT QUESTION");
      } else if (musicTitle.length() > 0) {
        Serial.printf("[MUSIC] Playing: %s (say 'Jelly stop it' or hold BOOT to stop)\n", musicTitle.c_str());
        showAvatar(AVATAR_IDLE, ("PLAY: " + musicTitle).substring(0, 21), ST77XX_MAGENTA, true);
        MediaStopMic mm;
        uint32_t musicStartMs = millis();
        if (micReady) drainMicBuffer(40);
        while (true) {
          if (digitalRead(BTN_PTT) == LOW) {
            delay(25);
            if (digitalRead(BTN_PTT) == LOW) {
              WiFiClient pC;
              WiFiClientSecure tC;
              HTTPClient sHttp;
              sHttp.setTimeout(5000);
              if (beginHttpUrl(sHttp, pC, tC, baseUrl + "/v1/music/stop")) {
                sHttp.POST("");
                sHttp.end();
              }
              tC.stop();
              pC.stop();
              if (piAudioMode) playPiSpeakerWithLipSync("/v1/tts/next_question/play_pi?fps=12");
              break;
            }
          }
          if (Serial.available()) {
            int ch = Serial.read();
            if (ch == 'q' || ch == 'Q' || ch == 's' || ch == 'S') {
              WiFiClient pC;
              WiFiClientSecure tC;
              HTTPClient sHttp;
              sHttp.setTimeout(5000);
              if (beginHttpUrl(sHttp, pC, tC, baseUrl + "/v1/music/stop")) {
                sHttp.POST("");
                sHttp.end();
              }
              tC.stop();
              pC.stop();
              if (piAudioMode) playPiSpeakerWithLipSync("/v1/tts/next_question/play_pi?fps=12");
              break;
            }
          }
          pollMediaStopMic(mm, (millis() - musicStartMs) < 1500);
          if (mm.readyToSend) {
            if (checkJellyStopItWithPi(mm.recorded)) {
              if (piAudioMode) playPiSpeakerWithLipSync("/v1/tts/next_question/play_pi?fps=12");
              break;
            }
            mm = MediaStopMic(); // Not "Jelly stop it" -> reset monitor & keep song playing!
          }
          if (WiFi.status() == WL_CONNECTED) ArduinoOTA.handle();
          delay(15);
        }
        resetMicAndReady("ASK NEXT QUESTION");
      } else if (doneRoute == "STT_EMPTY") {
        showAvatar(AVATAR_IDLE, "SPEAK CLEARLY", ST77XX_YELLOW, true);
        delay(650);
        resetMicAndReady("READY (SPEAK)");
      } else {
        resetMicAndReady("ASK NEXT QUESTION");
      }
      return;
    }
    String errResp = http.getString();
    http.end();
    tlsClient.stop();
    plainClient.stop();
    Serial.printf("[VOICE_STREAM] HTTP %d -> fallback /v1/voice: %s\n", code, errResp.c_str());
  }

  String url = baseUrl + "/v1/voice?sample_rate=" + String(AUDIO_SAMPLE_RATE) + "&tts=1";
  if (!beginHttpUrl(http, plainClient, tlsClient, url)) {
    resetMicAndReady("CONN ERR - SPEAK");
    return;
  }
  http.addHeader("Content-Type", "application/octet-stream");
  http.addHeader("Connection", "close");

  int code = http.POST(recBuf, recordedBytes);
  String resp = http.getString();
  http.end();
  tlsClient.stop();
  plainClient.stop();

  if (code == 200) {
    handleJellyResponse(resp, true);
  } else {
    Serial.printf("[VOICE] HTTP %d: %s\n", code, resp.c_str());
    showAvatar(AVATAR_IDLE, "VOICE ERR " + String(code), ST77XX_RED, true);
    delay(800);
  }
  resetMicAndReady("ASK NEXT QUESTION");
}

void pushPreRoll(const uint8_t *data, size_t n) {
  if (!preRollBuf || n == 0) return;
  for (size_t i = 0; i < n; i++) {
    preRollBuf[preRollPos++] = data[i];
    if (preRollPos >= PREROLL_BYTES) {
      preRollPos = 0;
      preRollFull = true;
    }
  }
}

size_t copyPreRollToRecBuf() {
  if (!preRollBuf || !recBuf) return 0;
  if (!preRollFull) {
    memcpy(recBuf, preRollBuf, preRollPos);
    return preRollPos;
  }
  size_t tail = PREROLL_BYTES - preRollPos;
  memcpy(recBuf, preRollBuf + preRollPos, tail);
  memcpy(recBuf + tail, preRollBuf, preRollPos);
  return PREROLL_BYTES;
}

void pollHandsFreeVad() {
  if (!alwaysListen || !micReady || !recBuf || WiFi.status() != WL_CONNECTED) return;
  uint8_t frame[512];
  size_t got = i2sMic.readBytes((char *)frame, sizeof(frame));
  if (got == 0) return;

  pushPreRoll(frame, got);
  uint32_t amp = chunkAbsMean(frame, got);
  if (amp >= vadThreshold) {
    vadSpeechStreak++;
  } else {
    vadSpeechStreak = 0;
  }
  if (vadSpeechStreak < 6) return; // Need ~96ms continuous clear voice near mic

  Serial.printf("[VAD] Clear voice detected (amp=%u >= %u) -> Listening...\n", (unsigned)amp, (unsigned)vadThreshold);
  showAvatar(AVATAR_LISTEN, "LISTENING...", ST77XX_CYAN, true);

  size_t recorded = copyPreRollToRecBuf();
  uint32_t lastVoiceMs = millis();
  uint32_t tStart = lastVoiceMs;
  uint32_t silenceThresh = max((uint32_t)400, (uint32_t)(vadThreshold * 6 / 10));
  uint32_t activeFrames = 0;
  uint32_t peakAmp = amp;

  while (recorded < MAX_REC_BYTES) {
    if (Serial.available()) break;
    size_t toRead = min((size_t)512, MAX_REC_BYTES - recorded);
    size_t n = i2sMic.readBytes((char *)(recBuf + recorded), toRead);
    if (n > 0) {
      uint32_t a = chunkAbsMean(recBuf + recorded, n);
      recorded += n;
      if (a > peakAmp) peakAmp = a;
      if (a >= (uint32_t)(vadThreshold * 80 / 100)) {
        activeFrames++;
      }
      if (a >= silenceThresh) {
        lastVoiceMs = millis();
      }
      if ((millis() - lastVoiceMs) >= 850 && (millis() - tStart) >= 550) {
        break; // ~0.85s silence ends utterance cleanly
      }
    } else {
      delay(2);
    }
  }
  uint32_t durMs = millis() - tStart;
  if (durMs < 500 || activeFrames < 4 || peakAmp < (uint32_t)(vadThreshold * 105 / 100)) {
    Serial.printf("[VAD] Ignored short noise (dur=%ums active=%u peak=%u thresh=%u)\n",
                  (unsigned)durMs, (unsigned)activeFrames, (unsigned)peakAmp, (unsigned)vadThreshold);
    showAvatar(AVATAR_IDLE, alwaysListen ? "READY (SPEAK)" : "JELLY READY", ST77XX_GREEN, true);
    drainMicBuffer(120);
    return;
  }
  Serial.printf("[VAD] Clear voice captured %u bytes (%u ms, active=%u, peak=%u)\n",
                (unsigned)recorded, (unsigned)durMs, (unsigned)activeFrames, (unsigned)peakAmp);
  voiceBusy = true;
  postVoiceBufferAndRespond(recorded);
  voiceBusy = false;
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
  Serial.printf("[MIC] Captured %u bytes (%u ms)\n", (unsigned)recorded, (unsigned)(millis() - t0));
  postVoiceBufferAndRespond(recorded);
}

// ── Idle Eye-Blink Scheduler ──────────────────────────────────────────────
void updateIdleBlink() {
  uint32_t elapsed = (millis() - lastBlinkCycleMs) % 3000;
  AvatarState target = AVATAR_IDLE;
  if (elapsed >= 2200 && elapsed < 2260) target = AVATAR_HALF;
  else if (elapsed >= 2260 && elapsed < 2380) target = AVATAR_BLINK;
  else if (elapsed >= 2380 && elapsed < 2440) target = AVATAR_HALF;

  if (target != currentDrawnFrame) {
    String label = (WiFi.status() == WL_CONNECTED) ? (alwaysListen ? "READY (SPEAK)" : "JELLY READY") : "SET_WIFI via USB";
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
  } else if (line == "VIDEO_DEMO") {
    playVideoFromUrl("/v1/video/frames?demo=1&fps=10");
    resetMicAndReady("ASK NEXT QUESTION");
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
  } else if (line == "VAD_ON") {
    prefs.begin("jelly", false); prefs.putBool("vad", true); prefs.end();
    alwaysListen = true;
    calibrateMicFloor();
    Serial.println("[CFG] Hands-free voice listening ON");
  } else if (line == "VAD_OFF") {
    prefs.begin("jelly", false); prefs.putBool("vad", false); prefs.end();
    alwaysListen = false;
    Serial.println("[CFG] Hands-free voice listening OFF (use BOOT button)");
  } else if (line == "RECAL_MIC") {
    calibrateMicFloor();
  } else if (line == "CAM_ON") {
    cameraStreamEnabled = true;
    Serial.printf("[CAM] Streaming enabled (cameraReady=%d)\n", cameraReady ? 1 : 0);
  } else if (line == "CAM_OFF") {
    cameraStreamEnabled = false;
    Serial.println("[CAM] Streaming paused");
  } else if (line.startsWith("SET_CAM_URL ")) {
    String u = line.substring(12);
    u.trim();
    if (u.length() >= 8) {
      camUrl = u;
      Serial.printf("[CAM] Upload URL set to: %s\n", camUrl.c_str());
    }
  } else if (line.startsWith("SET_VAD ")) {
    uint32_t val = (uint32_t)line.substring(8).toInt();
    if (val >= 150 && val <= 6000) {
      vadThreshold = val;
      Serial.printf("[CFG] VAD threshold manually set to %u\n", (unsigned)vadThreshold);
    }
  } else if (line == "STATUS") {
    Serial.printf("SSID=%s | WIFI=%s | AUDIO=%s | VAD=%s(%u) | URL=%s | PSRAM=%d | FREE_PSRAM=%u\n",
                  wifiSsid.c_str(),
                  WiFi.status() == WL_CONNECTED ? WiFi.localIP().toString().c_str() : "DISCONNECTED",
                  piAudioMode ? "PI_BT" : "ESP32_SPK",
                  alwaysListen ? "ON" : "OFF",
                  (unsigned)vadThreshold,
                  baseUrl.c_str(),
                  psramFound() ? 1 : 0,
                  (unsigned)ESP.getFreePsram());
  } else if (line == "HELP") {
    Serial.println("Commands: SET_WIFI <ssid>|<pass> | SET_URL <url> | AUDIO_PI | AUDIO_ESP | VAD_ON | VAD_OFF | CAM_ON | CAM_OFF | RECAL_MIC | ASK <text> | VIDEO <url|topic> | STATUS");
  } else {
    sendTextQuery(line, true);
  }
}

// ── Background Camera Upload Task (Tailscale Face Detection Stream; NEVER on TFT) ──
bool initEsp32Camera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = CAM_Y2;
  config.pin_d1       = CAM_Y3;
  config.pin_d2       = CAM_Y4;
  config.pin_d3       = CAM_Y5;
  config.pin_d4       = CAM_Y6;
  config.pin_d5       = CAM_Y7;
  config.pin_d6       = CAM_Y8;
  config.pin_d7       = CAM_Y9;
  config.pin_xclk     = CAM_XCLK;
  config.pin_pclk     = CAM_PCLK;
  config.pin_vsync    = CAM_VSYNC;
  config.pin_href     = CAM_HREF;
  config.pin_sccb_sda = CAM_SIOD;
  config.pin_sccb_scl = CAM_SIOC;
  config.pin_pwdn     = CAM_PWDN;
  config.pin_reset    = CAM_RESET;
  config.xclk_freq_hz = 20000000;
  config.frame_size   = FRAMESIZE_QVGA; // 320x240 RGB565 -> software JPEG (100% reliable on OV3660)
  config.pixel_format = PIXFORMAT_RGB565;
  config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;
  config.fb_location  = psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  config.jpeg_quality = 16;
  config.fb_count     = psramFound() ? 2 : 1;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[CAM] init failed: 0x%x (continuing without camera)\n", err);
    return false;
  }
  sensor_t *s = esp_camera_sensor_get();
  if (s) {
    Serial.printf("[CAM] sensor PID=0x%x VER=0x%x\n", s->id.PID, s->id.VER);
    if (s->id.PID == OV3660_PID) {
      s->set_vflip(s, 1);
      s->set_brightness(s, 1);
      s->set_saturation(s, -2);
    }
    s->set_framesize(s, FRAMESIZE_QVGA);
  }
  Serial.println("[CAM] Camera ready (QVGA RGB565->JPEG -> Pi Tailscale stream, TFT unaffected)");
  return true;
}

void cameraUploadTask(void *pvParameters) {
  (void)pvParameters;
  uint32_t sentOk = 0;
  uint32_t lastErrLogMs = 0;
  bool connOpen = false;
  String activeUrl = "";
  WiFiClientSecure tlsClient;
  tlsClient.setInsecure();
  WiFiClient plainClient;
  HTTPClient http;
  http.setReuse(true);
  http.setTimeout(3500);
  Serial.println("[CAM] upload task started (keep-alive fast mode)");

  for (;;) {
    if (!cameraReady || !cameraStreamEnabled || voiceBusy || WiFi.status() != WL_CONNECTED || baseUrl.length() < 8) {
      if (connOpen && (!cameraStreamEnabled || WiFi.status() != WL_CONNECTED)) {
        http.end();
        connOpen = false;
      }
      vTaskDelay(pdMS_TO_TICKS(150));
      continue;
    }

    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb || fb->len < 200) {
      if (fb) esp_camera_fb_return(fb);
      vTaskDelay(pdMS_TO_TICKS(20));
      continue;
    }

    uint8_t *jpgOut = nullptr;
    size_t jpgLen = 0;
    bool ownsJpg = false;
    if (fb->format == PIXFORMAT_JPEG) {
      jpgOut = fb->buf;
      jpgLen = fb->len;
    } else {
      if (frame2jpg(fb, 55, &jpgOut, &jpgLen) && jpgOut && jpgLen >= 200) {
        ownsJpg = true;
      } else {
        esp_camera_fb_return(fb);
        vTaskDelay(pdMS_TO_TICKS(20));
        continue;
      }
    }

    // Prefer direct local LAN URL (zero TLS / zero Tailscale relay -> 4-8x faster FPS!)
    String url = camUrl.length() >= 8 ? camUrl : (baseUrl + "/v1/camera/frame");
    if (url.endsWith("/")) url.remove(url.length() - 1);

    if (!connOpen || url != activeUrl) {
      if (connOpen) http.end();
      activeUrl = url;
      connOpen = url.startsWith("https://")
                     ? http.begin(tlsClient, url)
                     : http.begin(plainClient, url);
    }

    int code = -999;
    if (connOpen) {
      http.addHeader("Content-Type", "image/jpeg");
      code = http.POST(jpgOut, jpgLen);
      if (code <= 0) {
        // Socket closed/stale — reset and if LAN fails, fall back cleanly to Tailscale baseUrl
        http.end();
        connOpen = false;
        if (camUrl == activeUrl && baseUrl.length() >= 8) {
          String fbUrl = baseUrl;
          if (fbUrl.endsWith("/")) fbUrl.remove(fbUrl.length() - 1);
          fbUrl += "/v1/camera/frame";
          activeUrl = fbUrl;
          connOpen = fbUrl.startsWith("https://")
                         ? http.begin(tlsClient, fbUrl)
                         : http.begin(plainClient, fbUrl);
          if (connOpen) {
            http.addHeader("Content-Type", "image/jpeg");
            code = http.POST(jpgOut, jpgLen);
            if (code <= 0) {
              http.end();
              connOpen = false;
            }
          }
        }
      }
    }

    if (ownsJpg && jpgOut) free(jpgOut);
    esp_camera_fb_return(fb);

    if (code == 200) {
      sentOk++;
      if (sentOk == 1 || sentOk % 50 == 0) {
        Serial.printf("[CAM] POST ok=%u code=200 len=%u\n", (unsigned)sentOk, (unsigned)jpgLen);
      }
      vTaskDelay(pdMS_TO_TICKS(80));
    } else {
      if (millis() - lastErrLogMs >= 4000) {
        lastErrLogMs = millis();
        Serial.printf("[CAM] POST retry code=%d len=%u\n", code, (unsigned)jpgLen);
      }
      vTaskDelay(pdMS_TO_TICKS(120));
    }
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
    recBuf     = (uint8_t *)ps_malloc(MAX_REC_BYTES);
    preRollBuf = (uint8_t *)ps_malloc(PREROLL_BYTES);
    jpgBuf     = (uint8_t *)ps_malloc(MAX_JPG_FRAME_LEN);
  } else {
    recBuf     = (uint8_t *)malloc(64000);
    preRollBuf = (uint8_t *)malloc(PREROLL_BYTES);
    jpgBuf     = (uint8_t *)malloc(32768);
  }

  tftSPI.begin(TFT_SCK, -1, TFT_MOSI, TFT_CS);
  // IMPORTANT: Use INITR_BLACKTAB (0x02), NOT INITR_REDTAB (0x01 == INITR_144GREENTAB in Adafruit_ST7735,
  // which clips the display to 128x128 leaving a 32px static strip and swaps Red/Blue via BGR mode).
  tft.initR(INITR_BLACKTAB);
  tft.setSPISpeed(32000000);
  tft.setRotation(1); // Landscape 160x128 upright on OceanLabz Expansion PCB (RGB order, full 160x128)
  tft.fillScreen(ST77XX_BLACK);
  TJpgDec.setJpgScale(1);
  TJpgDec.setSwapBytes(false);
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

  // Initialize camera BEFORE Wi-Fi/OTA so contiguous internal DMA DRAM is abundant
  cameraReady = initEsp32Camera();

  loadConfig();
  ensureWiFi();
  if (cameraReady) {
    xTaskCreatePinnedToCore(cameraUploadTask, "camUpload", 12288, nullptr, 1, nullptr, 0);
  }
  calibrateMicFloor();
  lastBlinkCycleMs = millis();
  Serial.println("Jelly is hands-free ready! Just speak (or press BOOT / type HELP).");
}

void loop() {
  if (WiFi.status() == WL_CONNECTED) {
    ArduinoOTA.handle();
  } else {
    static uint32_t lastWifiRetryMs = 0;
    if (millis() - lastWifiRetryMs >= 10000) {
      lastWifiRetryMs = millis();
      ensureWiFi(8000);
    }
  }
  if (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    handleSerialLine(cmd);
  }
  if (digitalRead(BTN_PTT) == LOW) {
    delay(25);
    if (digitalRead(BTN_PTT) == LOW) {
      voiceBusy = true;
      recordAndSendVoice();
      voiceBusy = false;
      while (digitalRead(BTN_PTT) == LOW) delay(10);
      lastBlinkCycleMs = millis();
    }
  } else {
    updateIdleBlink();
    pollHandsFreeVad();
  }
  delay(8);
}
