"""
Jelly Voice (STT/TTS) & ESP32 Display Video Stream Helper
=========================================================
Optional lightweight voice + video-link pipeline for Raspberry Pi 5 (8 GB) & ESP32-S3:
- Offline STT via faster-whisper (tiny.en int8, zero PyTorch)
- Offline TTS via piper-tts (with espeak-ng fallback) -> 16 kHz 16-bit mono WAV / raw PCM
- Video link resolution (direct MP4/WebM or yt-dlp) -> ffmpeg 160x128 MJPEG frame stream
  formatted as `[uint32_le frame_len][jpeg_bytes]` for 1.8" ST7735 TFT playback.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import uuid
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, Tuple
from urllib.parse import urlparse


URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
VIDEO_PLAY_RE = re.compile(
    r"\b(?:play|watch|stream|open|show|run|chala(?:o|na| do)?)\b.*\b(?:video|youtube|clip|movie|reel|on\s+(?:screen|display))\b"
    r"|\b(?:video|youtube)\b.*\b(?:play|watch|stream|open|show|run|chala(?:o|na| do)?)\b"
    r"|\bopen\s+(?:this\s+|the\s+)?(?:link|url)\b",
    re.IGNORECASE,
)


VIDEO_STOP_RE = re.compile(
    r"^\s*(?:please\s+|hey\s+jelly\s+|jelly\s+|ok(?:ay)?\s+)*"
    r"(?:(?:stop|pause|close|cancel|exit|end|quit|turn\s+off|shut\s+off)\s+"
    r"(?:this\s+|the\s+|my\s+|that\s+)?(?:video|youtube|clip|movie|stream|playback|playing|it|now)|"
    r"video\s+(?:stop|band(?:\s+karo)?|roko|off)|"
    r"(?:stop|pause|band\s+karo|roko)(?:\s+now|\s+please)?)\s*[.!?]*\s*$",
    re.IGNORECASE,
)


WAKE_PREFIX_RE = re.compile(
    r"^\s*(?:hey\s+|hi\s+|hello\s+|ok(?:ay)?\s+|yo\s+)*"
    r"(?:jelly|jely|jellie|gelly|geli|shelly|kelly)\b[\s,.:;!?-]*",
    re.IGNORECASE,
)


def extract_wake_command(message: str) -> Tuple[bool, str]:
    """
    Detect if utterance starts with the wake word ('Jelly' / 'Hey Jelly').
    Returns (has_wake, remainder_query).
    """
    text = (message or "").strip()
    if not text:
        return False, ""
    m = WAKE_PREFIX_RE.match(text)
    if not m:
        return False, text
    rem = text[m.end() :].strip(" ,.:;!?-")
    if re.fullmatch(r"(?:please|hello|hi|listen|wake\s+up)", rem, re.IGNORECASE):
        rem = ""
    return True, rem


def detect_wake_intent(message: str) -> bool:
    """Return True when the user calls only the wake word ('Jelly' / 'Hey Jelly')."""
    has_wake, rem = extract_wake_command(message)
    return has_wake and rem == ""


def detect_video_stop_intent(message: str) -> bool:
    """Return True when the user asks to stop/pause/close the currently playing video."""
    text = (message or "").strip()
    if not text:
        return False
    if VIDEO_STOP_RE.search(text):
        return True
    return bool(
        re.search(
            r"\b(?:stop|pause|cancel|close|end|quit)\s+(?:this\s+|the\s+)?(?:video|stream|playback)\b"
            r"|\bvideo\s+(?:band\s+karo|roko)\b",
            text,
            re.IGNORECASE,
        )
    )


def is_safe_media_url(url: str) -> bool:
    """Allow only http(s) URLs and block cloud metadata / empty hosts."""
    try:
        parsed = urlparse((url or "").strip())
    except Exception:
        return False
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if not host or host == "169.254.169.254":
        return False
    return True


def detect_video_intent(message: str) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Detect whether the user wants to open a link / play a video on the ESP32 screen.
    Returns (is_video_request, direct_url, search_topic).
    """
    text = (message or "").strip()
    if not text:
        return False, None, None
    m_url = URL_RE.search(text)
    direct_url = m_url.group(0).rstrip(".,);!") if m_url else None
    if not VIDEO_PLAY_RE.search(text):
        return False, None, None
    if direct_url and is_safe_media_url(direct_url):
        return True, direct_url, None
    cleaned = URL_RE.sub("", text)
    cleaned = re.sub(
        r"\b(?:please|can you|could you|jelly|open|this|the|link|url|and|play|watch|stream|show|me|a|video|youtube|of|on|about|for|karo|chala|do)\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    topic = re.sub(r"\s+", " ", cleaned).strip(" ?.!:,")
    return True, None, (topic or None)


_NOTICE_LINE_RE = re.compile(r"^>\s*(?:⚠️|Notice:|This answer was generated).*$", re.IGNORECASE)
_VERIFIED_SOURCES_BLOCK_RE = re.compile(r"\bVerified\s+Sources?:.*$", re.IGNORECASE | re.DOTALL)
_CITATION_TAIL_RE = re.compile(r"\s*\((?:Source|Date):[^)]+\)", re.IGNORECASE)
_PLAIN_SOURCE_TAIL_RE = re.compile(r"\s*\bSource\s*:[^\n.!?]+", re.IGNORECASE)
_BRACKET_CITE_RE = re.compile(r"\s*\[\d+\]")
_NOTES_LEAD_RE = re.compile(
    r"^(?:from\s+the\s+notes(?:\s+here)?|according\s+to\s+the\s+(?:passage|context|notes)|the\s+context\s+states\s+that)\s*,?\s*",
    re.IGNORECASE,
)


def clean_text_for_tts(text: str) -> str:
    """Strip UI notice banners, source attributions, URLs, citations, and filler prefixes before speaking."""
    lines = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or _NOTICE_LINE_RE.match(line):
            continue
        if re.match(r"^verified\s+sources?:\s*$", line, re.IGNORECASE):
            break
        lines.append(line.lstrip("> ").strip())
    joined = " ".join(lines)
    joined = _VERIFIED_SOURCES_BLOCK_RE.sub("", joined)
    joined = _CITATION_TAIL_RE.sub("", joined)
    joined = _PLAIN_SOURCE_TAIL_RE.sub("", joined)
    joined = _BRACKET_CITE_RE.sub("", joined)
    joined = URL_RE.sub("", joined)
    joined = _NOTES_LEAD_RE.sub("", joined)
    joined = re.sub(r"[*_`#]+", "", joined)
    joined = re.sub(r"\s+([.,!?;:])", r"\1", joined)
    joined = re.sub(r"([.!?])\s*\1+", r"\1", joined)
    return re.sub(r"\s+", " ", joined).strip()


_SENTENCE_SPLIT_RE = re.compile(r"(.+?(?:[.!?]+(?:\s+|$)|\n+))", re.DOTALL)
_CLAUSE_SPLIT_RE = re.compile(r"(.+?[,;:]\s+)", re.DOTALL)


def split_ready_tts_chunks(buf: str, min_sentence_chars: int = 18, clause_flush_chars: int = 55) -> Tuple[list[str], str]:
    """Extract speakable completed sentences (or long clauses) from streaming LLM text."""
    ready: list[str] = []
    rem = buf
    while True:
        m = _SENTENCE_SPLIT_RE.match(rem)
        if m and len(m.group(1).strip()) >= min_sentence_chars:
            cleaned = clean_text_for_tts(m.group(1))
            if cleaned:
                ready.append(cleaned)
            rem = rem[m.end() :]
            continue
        if len(rem) >= clause_flush_chars:
            mc = _CLAUSE_SPLIT_RE.match(rem)
            if mc and len(mc.group(1).strip()) >= 24:
                cleaned = clean_text_for_tts(mc.group(1))
                if cleaned:
                    ready.append(cleaned)
                rem = rem[mc.end() :]
                continue
        break
    return ready, rem


NEXT_QUESTION_PROMPT = "Say Jelly whenever you need me."
WAKE_PROMPT = "Yes, how can I help?"
VIDEO_STOPPED_PROMPT = "Video stopped. Say Jelly whenever you need me."
MUSIC_STOPPED_PROMPT = "Music stopped. Say Jelly whenever you need me."
GENERIC_ERROR_PROMPT = "Sorry, something went wrong. Please try again."

_STT_NOISE_PHRASES = {
    "you", "yeah", "yes", "no", "ok", "okay", "oh", "uh", "um", "hmm", "hm",
    "bye", "thank you", "thanks", "thanks for watching", "thank you for watching",
    "please subscribe", "music", "applause", "silence", "subtitles by", "amara org",
}


_CAMPUS_WHISPER_PROMPT = (
    "Jelly, hey jelly, stop the video, stop this video, stop video, stop playing, "
    "PIET, Panipat Institute of Engineering and Technology, Samalkha, Kurukshetra University, "
    "BTech, CSE, AIML, HOD, Chairman Hari Om Tayal, Rakesh Tayal, Shubham Tayal, "
    "CSK, Chennai Super Kings, IPL."
)

_CAMPUS_CTX_WORDS = (
    r"chairman|hod|director|principal|professor|faculty|department|college|campus|institute|"
    r"fees?|tuition|hostel|bus|transport|admission|placement|syllabus|timetable|datesheet|"
    r"calendar|library|canteen|notice|scholarship|btech|mtech|mba|mca|bba|bca|cse|aiml|aids|ece|"
    r"tayal|panipat|samalkha|kuk|kurukshetra|naac|nba|aicte|seats?|intake|branch(?:es)?"
)


def normalize_campus_transcript(text: str) -> str:
    """Fix common Whisper tiny.en mishearings of 'PIET' and 'Panipat Institute of Engineering'."""
    out = (text or "").strip()
    if not out:
        return ""
    # Common spelling variants for Panipat & Engineering
    out = re.sub(r"\bpani\s*(?:pat|path|put|pet|pt)\b", "Panipat", out, flags=re.IGNORECASE)
    out = re.sub(r"\beng(?:err?ing|inerr?ing|inering|ineerng|ineernig)\b", "Engineering", out, flags=re.IGNORECASE)
    # Unambiguous spoken spellings of PIET
    out = re.sub(r"\bp\.?\s*i\.?\s*e\.?\s*t\.?\b", "PIET", out, flags=re.IGNORECASE)
    out = re.sub(r"\b(?:pi\s+at|pie\s+it|pi\s+it|piate|piete|pyat|biet|biat|pait|peit|piety)\b", "PIET", out, flags=re.IGNORECASE)
    # Context-guarded phonetic confusions ('bite', 'pate', 'peat', 'pete', 'byte', 'bight', 'payet', 'paet')
    # Only rewrite when a college/campus word appears in the same utterance so normal English stays untouched.
    if re.search(rf"\b(?:{_CAMPUS_CTX_WORDS})\b", out, re.IGNORECASE) or re.search(
        r"\b(?:tell\s+me\s+about|about|who\s+is|in|of|at|from)\s+(?:bite|pate|peat|pete|byte|bight|payet|paet)\b",
        out,
        re.IGNORECASE,
    ):
        out = re.sub(r"\b(?:bite|pate|peat|pete|byte|bight|payet|paet)\b", "PIET", out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()


def is_clear_transcript(text: str) -> bool:
    """Reject Whisper silence hallucinations and noisy single-word fragments."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned or cleaned in _STT_NOISE_PHRASES:
        return False
    words = [w for w in cleaned.split() if len(w) >= 2]
    # Require at least 2 meaningful words unless it's a clear greeting/stop/command word
    if len(words) < 2 and cleaned not in {
        "hello", "hi", "hey", "jelly", "jely", "jellie", "gelly", "geli", "shelly", "kelly",
        "help", "stop", "pause", "cancel", "close", "quit", "band", "roko",
    }:
        return False
    return True


def pcm16_to_wav(pcm_bytes: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Wrap raw signed 16-bit little-endian PCM into a standard WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def ensure_wav_bytes(audio_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Accept WAV or raw s16le PCM and return valid WAV bytes."""
    if len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        return audio_bytes
    return pcm16_to_wav(audio_bytes, sample_rate=sample_rate, channels=1)


def wav_to_pcm16(wav_bytes: bytes) -> bytes:
    """Extract raw signed 16-bit PCM payload from WAV bytes."""
    if len(wav_bytes) >= 12 and wav_bytes[:4] == b"RIFF":
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            return wf.readframes(wf.getnframes())
    return wav_bytes


def compute_lipsync_timeline(wav_bytes: bytes, fps: int = 12) -> str:
    """Encode 16-bit WAV amplitude at `fps` into compact '0'/'1'/'2' mouth frames."""
    import array

    sr = 16000
    pcm_raw = wav_bytes
    if len(wav_bytes) >= 12 and wav_bytes[:4] == b"RIFF":
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr = wf.getframerate() or 16000
            pcm_raw = wf.readframes(wf.getnframes())
    samples = array.array("h")
    usable = len(pcm_raw) - (len(pcm_raw) % 2)
    samples.frombytes(pcm_raw[:usable])
    if not samples:
        return "0"

    step = max(1, sr // max(1, int(fps)))
    out = []
    for i in range(0, len(samples), step):
        win = samples[i : i + step]
        avg_amp = sum(abs(x) for x in win) / max(1, len(win))
        if avg_amp > 2100:
            out.append("2")
        elif avg_amp > 650:
            out.append("1")
        else:
            out.append("0")
    return "".join(out) or "0"


def iter_mjpeg_to_esp32_frames(stdout_stream: Any) -> Iterator[bytes]:
    """
    Parse raw MJPEG byte stream (SOI 0xFFD8 .. EOI 0xFFD9) and yield
    `[4-byte little-endian uint32 len][jpeg_bytes]` chunks followed by 0-length EOF.
    """
    buf = bytearray()
    SOI = b"\xff\xd8"
    EOI = b"\xff\xd9"
    while True:
        chunk = stdout_stream.read(8192)
        if not chunk:
            break
        buf.extend(chunk)
        while True:
            start = buf.find(SOI)
            if start < 0:
                if len(buf) > 1:
                    del buf[:-1]
                break
            if start > 0:
                del buf[:start]
            end = buf.find(EOI, 2)
            if end < 0:
                break
            frame = bytes(buf[: end + 2])
            del buf[: end + 2]
            yield struct.pack("<I", len(frame)) + frame
    yield struct.pack("<I", 0)


class VoiceVideoService:
    """Coordinates optional STT, TTS, video-link resolution, and ESP32 frame streaming."""

    def __init__(
        self,
        stt_fn: Optional[Callable[[bytes], str]] = None,
        tts_fn: Optional[Callable[[str], bytes]] = None,
        video_search_fn: Optional[Callable[[str], Optional[str]]] = None,
        max_cached_items: int = 16,
    ) -> None:
        self._stt_fn = stt_fn
        self._tts_fn = tts_fn
        self._video_search_fn = video_search_fn
        self._max_cached = max_cached_items
        self._tts_cache: OrderedDict[str, bytes] = OrderedDict()
        self._prompt_cache: Dict[str, Tuple[bytes, str]] = {}
        self._video_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._active_video_procs: set = set()
        self._video_lock = threading.Lock()
        self._whisper_model = None
        self._piper_voice = None
        self._kokoro = None
        self._kokoro_style = None

    def _put_lru(self, cache: OrderedDict, key: str, value: Any) -> None:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > self._max_cached:
            cache.popitem(last=False)

    # ── Video registration & lookup ────────────────────────────────────────
    def register_video(self, source_url: str, title: str = "") -> str:
        vid = uuid.uuid4().hex[:10]
        self._put_lru(
            self._video_cache,
            vid,
            {"url": source_url, "title": title, "created_at": time.time()},
        )
        return vid

    def get_video(self, vid: str) -> Optional[Dict[str, Any]]:
        return self._video_cache.get(vid)

    def _extract_formats_from_info(self, info: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], Optional[Dict[str, str]]]:
        """Pick best fast-decode video stream (<=360p H.264/MP4 preferred) and audio stream URLs from yt-dlp JSON."""
        entry = info["entries"][0] if isinstance(info.get("entries"), list) and info["entries"] else info
        if not isinstance(entry, dict):
            return None, None, None
        http_headers = entry.get("http_headers") if isinstance(entry.get("http_headers"), dict) else None
        fmts = entry.get("formats") or []

        muxed_cands = []
        vid_cands = []
        aud_cands = []
        for f in fmts:
            furl = (f.get("url") or "").strip()
            if not is_safe_media_url(furl):
                continue
            vcodec = str(f.get("vcodec") or "none").lower()
            acodec = str(f.get("acodec") or "none").lower()
            ext = str(f.get("ext") or "").lower()
            proto = str(f.get("protocol") or "").lower()
            h = int(f.get("height") or 0)
            hdrs = f.get("http_headers") if isinstance(f.get("http_headers"), dict) else http_headers

            # Skip storyboards / mhtml / drm
            if ext == "mhtml" or vcodec == "images":
                continue
            is_https = proto in ("https", "http")
            is_hls = "m3u8" in proto

            if vcodec != "none" and acodec != "none":
                score = (100 if is_https else 50) + (30 if 120 <= h <= 360 else (10 if h <= 480 else -10)) + (20 if ext == "mp4" else 0) + (15 if "avc" in vcodec or "h264" in vcodec else 0)
                muxed_cands.append((score, furl, hdrs))
            elif vcodec != "none":
                # Prefer direct HTTPS 240p/360p H.264 (fast decode on Pi CPU & matches 160x128 TFT)
                score = (
                    (120 if is_https else (70 if is_hls else 0))
                    + (40 if 140 <= h <= 360 else (20 if h <= 480 else 0))
                    + (35 if "avc" in vcodec or "h264" in vcodec else (10 if "vp9" in vcodec else 0))
                    + (15 if ext == "mp4" else 0)
                )
                vid_cands.append((score, furl, hdrs))
            elif acodec != "none":
                tbr = float(f.get("abr") or f.get("tbr") or 0.0)
                score = (100 if is_https else (60 if is_hls else 0)) + (20 if ext in ("m4a", "mp4") else 0) + (tbr * 0.05)
                aud_cands.append((score, furl, hdrs))

        if muxed_cands:
            muxed_cands.sort(key=lambda x: x[0], reverse=True)
            _, best_u, best_h = muxed_cands[0]
            return best_u, best_u, best_h

        best_v_url, best_v_hdr = (None, http_headers)
        if vid_cands:
            vid_cands.sort(key=lambda x: x[0], reverse=True)
            _, best_v_url, best_v_hdr = vid_cands[0]
        elif is_safe_media_url(entry.get("url") or ""):
            best_v_url = entry.get("url")

        best_a_url = None
        if aud_cands:
            aud_cands.sort(key=lambda x: x[0], reverse=True)
            best_a_url = aud_cands[0][1]

        return best_v_url, best_a_url, best_v_hdr

    def resolve_video_query(self, query: str) -> Tuple[bool, Optional[str], Optional[str], Optional[str]]:
        """
        If query asks to open a link / play video:
        Returns (True, video_id, webpage_or_media_url, error_msg).
        Pre-resolves direct video/audio streams via a single `yt-dlp -J` call so ESP32 playback starts immediately.
        """
        is_vid, direct_url, topic = detect_video_intent(query)
        if not is_vid:
            return False, None, None, None

        target_url = direct_url
        video_url = None
        audio_url = None
        http_headers = None
        resolved_title = topic or direct_url or ""

        if direct_url and is_safe_media_url(direct_url):
            path_lower = urlparse(direct_url).path.lower()
            if any(path_lower.endswith(ext) for ext in (".mp4", ".webm", ".mkv", ".mov", ".avi", ".m3u8")):
                video_url = direct_url
                audio_url = direct_url
            else:
                info = self._ytdlp_dump_json(direct_url)
                if info:
                    entry = info["entries"][0] if isinstance(info.get("entries"), list) and info["entries"] else info
                    if isinstance(entry, dict):
                        resolved_title = entry.get("title") or resolved_title
                        target_url = entry.get("webpage_url") or target_url
                    video_url, audio_url, http_headers = self._extract_formats_from_info(info)
        elif topic:
            if self._video_search_fn is not None:
                target_url = self._video_search_fn(topic)
            else:
                info = self._ytdlp_dump_json(f"ytsearch1:{topic}")
                if info:
                    entry = info["entries"][0] if isinstance(info.get("entries"), list) and info["entries"] else info
                    if isinstance(entry, dict):
                        wurl = (entry.get("webpage_url") or "").strip()
                        if is_safe_media_url(wurl):
                            target_url = wurl
                        resolved_title = entry.get("title") or resolved_title
                    video_url, audio_url, http_headers = self._extract_formats_from_info(info)
                if not target_url:
                    target_url = self._search_video_url(topic)

        if not target_url or not is_safe_media_url(target_url):
            return True, None, None, "I could not find a playable public video URL for that request."

        vid = uuid.uuid4().hex[:10]
        self._put_lru(
            self._video_cache,
            vid,
            {
                "url": target_url,
                "video_url": video_url,
                "audio_url": audio_url,
                "headers": http_headers,
                "title": resolved_title,
                "created_at": time.time(),
            },
        )
        return True, vid, target_url, None

    @staticmethod
    def _find_ytdlp() -> Optional[str]:
        found = shutil.which("yt-dlp")
        if found:
            return found
        cand = Path(sys.executable).resolve().parent / "yt-dlp"
        return str(cand) if cand.is_file() else None

    def _ytdlp_dump_json(self, target: str) -> Optional[Dict[str, Any]]:
        ytdlp = self._find_ytdlp()
        if not ytdlp:
            return None
        try:
            import json as _json
            proc = subprocess.run(
                [ytdlp, "--no-playlist", "--no-warnings", "-J", target],
                capture_output=True,
                text=True,
                timeout=18,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout and proc.stdout.strip():
                return _json.loads(proc.stdout)
        except Exception:
            return None
        return None

    def _search_video_url(self, topic: str) -> Optional[str]:
        ytdlp = self._find_ytdlp()
        if not ytdlp:
            return None
        try:
            proc = subprocess.run(
                [ytdlp, "--no-playlist", "--print", "webpage_url", f"ytsearch1:{topic}"],
                capture_output=True,
                text=True,
                timeout=12,
                check=False,
            )
            for line in (proc.stdout or "").splitlines():
                line = line.strip()
                if is_safe_media_url(line):
                    return line
        except Exception:
            return None
        return None

    def resolve_direct_media_url(self, webpage_or_media_url: str) -> Optional[str]:
        v_url, _ = self.resolve_media_streams(webpage_or_media_url)
        return v_url

    def resolve_media_streams(self, webpage_or_media_url: str) -> Tuple[Optional[str], Optional[str]]:
        """Resolve (video_url, audio_url) including YouTube separate DASH H.264/M4A formats."""
        path_lower = urlparse(webpage_or_media_url).path.lower()
        if any(path_lower.endswith(ext) for ext in (".mp4", ".webm", ".mkv", ".mov", ".avi", ".m3u8")):
            return webpage_or_media_url, webpage_or_media_url
        info = self._ytdlp_dump_json(webpage_or_media_url)
        if info:
            v_url, a_url, _ = self._extract_formats_from_info(info)
            if v_url:
                return v_url, (a_url or v_url)
        ytdlp = self._find_ytdlp()
        if not ytdlp:
            return webpage_or_media_url, None
        try:
            proc = subprocess.run(
                [
                    ytdlp,
                    "--no-playlist",
                    "-f",
                    "bestvideo[height<=360][vcodec^=avc1]/bestvideo[height<=360]/best[vcodec!=none][height<=360]/best",
                    "-g",
                    webpage_or_media_url,
                ],
                capture_output=True,
                text=True,
                timeout=18,
                check=False,
            )
            for line in (proc.stdout or "").splitlines():
                line = line.strip()
                if is_safe_media_url(line):
                    return line, None
        except Exception:
            pass
        return webpage_or_media_url, None

    @staticmethod
    def _ffmpeg_input_args(media_url: str, user_agent: Optional[str] = None) -> list[str]:
        args = []
        if media_url.startswith(("http://", "https://")):
            if user_agent:
                args += ["-user_agent", user_agent]
            if ".m3u8" not in media_url.lower():
                args += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "2"]
        args += ["-probesize", "2M", "-analyzeduration", "3000000"]
        return args

    def _register_video_proc(self, proc: Optional[subprocess.Popen]) -> None:
        if proc is None:
            return
        with self._video_lock:
            self._active_video_procs.add(proc)

    def _unregister_video_proc(self, proc: Optional[subprocess.Popen]) -> None:
        if proc is None:
            return
        with self._video_lock:
            self._active_video_procs.discard(proc)

    def stop_active_video(self) -> int:
        """Immediately stop any active Pi->ESP32 video/audio streaming subprocesses."""
        with self._video_lock:
            procs = list(self._active_video_procs)
            self._active_video_procs.clear()
        stopped = 0
        for p in procs:
            try:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=1.5)
                    stopped += 1
            except Exception:
                pass
        return stopped

    def stream_esp32_frames(
        self,
        source_url: str,
        width: int = 160,
        height: int = 128,
        fps: int = 12,
        max_seconds: int = 0,
        play_pi_audio: bool = False,
        demo: bool = False,
        pre_video_url: Optional[str] = None,
        pre_audio_url: Optional[str] = None,
        http_headers: Optional[Dict[str, str]] = None,
        start_seconds: int = 0,
    ) -> Iterator[bytes]:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            yield struct.pack("<I", 0)
            return

        w = max(64, min(320, int(width)))
        h = max(64, min(240, int(height)))
        r = max(2, min(24, int(fps)))
        start_pos = max(0, int(start_seconds))
        # max_seconds <= 0 means stream the full video cleanly (safety ceiling 30 min = 1800s)
        dur = 1800 if int(max_seconds) <= 0 else max(3, min(3600, int(max_seconds)))

        if demo:
            demo_dur = 12 if int(max_seconds) <= 0 else min(dur, 120)
            cmd = [
                ffmpeg, "-loglevel", "error", "-re",
                "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate={r}",
                "-t", str(demo_dur),
                "-pix_fmt", "yuvj420p",
                "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "8", "pipe:1",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self._register_video_proc(proc)
            try:
                assert proc.stdout is not None
                yield from iter_mjpeg_to_esp32_frames(proc.stdout)
            finally:
                self._unregister_video_proc(proc)
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass
            return

        media_url = pre_video_url
        audio_url = pre_audio_url
        if not media_url:
            media_url, resolved_aud = self.resolve_media_streams(source_url)
            if not audio_url:
                audio_url = resolved_aud
        media_url = media_url or source_url
        if not is_safe_media_url(media_url):
            yield struct.pack("<I", 0)
            return

        ua = (http_headers or {}).get("User-Agent") or "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        cmd = [ffmpeg, "-loglevel", "error", "-threads", "2", "-re"]
        cmd += self._ffmpeg_input_args(media_url, user_agent=ua)
        if start_pos > 0:
            cmd += ["-ss", str(start_pos)]
        cmd += [
            "-i",
            media_url,
            "-an",
            "-t",
            str(dur),
            "-vf",
            f"fps={r},scale={w}:{h}:force_original_aspect_ratio=decrease:flags=fast_bilinear,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,format=yuvj420p",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            "10",
            "pipe:1",
        ]
        audio_ff = None
        audio_play = None
        if play_pi_audio:
            aud_src = audio_url or media_url
            player = shutil.which("pw-play") or shutil.which("paplay") or shutil.which("aplay")
            if player and is_safe_media_url(aud_src):
                acmd = [ffmpeg, "-loglevel", "error", "-fflags", "+nobuffer", "-re"]
                acmd += self._ffmpeg_input_args(aud_src, user_agent=ua)
                if start_pos > 0:
                    acmd += ["-ss", str(start_pos)]
                acmd += ["-i", aud_src, "-t", str(dur), "-vn", "-f", "wav", "-ac", "1", "-ar", "22050", "pipe:1"]
                audio_ff = subprocess.Popen(acmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                play_args = [player, "-"] if os.path.basename(player) != "aplay" else [player, "-q", "-"]
                audio_play = subprocess.Popen(play_args, stdin=audio_ff.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if audio_ff.stdout is not None:
                    audio_ff.stdout.close()
                self._register_video_proc(audio_ff)
                self._register_video_proc(audio_play)

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._register_video_proc(proc)
        yielded = 0
        try:
            assert proc.stdout is not None
            for pkt in iter_mjpeg_to_esp32_frames(proc.stdout):
                if len(pkt) > 4:
                    yielded += 1
                yield pkt
        finally:
            stderr_tail = ""
            if proc.stderr is not None:
                try:
                    stderr_tail = proc.stderr.read().decode("utf-8", "ignore").strip()[-300:]
                except Exception:
                    pass
            if yielded == 0 and stderr_tail:
                print(f"[VIDEO_FFMPEG_ERR] {stderr_tail}")
            for p in (proc, audio_play, audio_ff):
                self._unregister_video_proc(p)
                if p is not None:
                    try:
                        p.kill()
                        p.wait(timeout=2)
                    except Exception:
                        pass

    def stream_esp32_video_audio(
        self,
        source_url: str,
        sample_rate: int = 16000,
        max_seconds: int = 45,
    ) -> Iterator[bytes]:
        media_url = self.resolve_direct_media_url(source_url) or source_url
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg or not is_safe_media_url(media_url):
            return
        sr = max(8000, min(24000, int(sample_rate)))
        dur = max(3, min(120, int(max_seconds)))
        cmd = [ffmpeg, "-loglevel", "error"]
        if media_url.startswith(("http://", "https://")):
            cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "2"]
        cmd += ["-i", media_url, "-t", str(dur), "-vn", "-f", "s16le", "-ac", "1", "-ar", str(sr), "pipe:1"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            assert proc.stdout is not None
            while True:
                chunk = proc.stdout.read(4096)
                if not chunk:
                    break
                yield chunk
        finally:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass

    # ── STT ────────────────────────────────────────────────────────────────
    def _wav_to_float32_16k(self, wav_bytes: bytes):
        import numpy as np

        sr = 16000
        ch = 1
        pcm_raw = wav_bytes
        if len(wav_bytes) >= 12 and wav_bytes[:4] == b"RIFF":
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                sr = wf.getframerate() or 16000
                ch = wf.getnchannels() or 1
                sw = wf.getsampwidth()
                if sr != 16000 or ch != 1 or sw != 2:
                    wav_16k = self._resample_wav_16k(wav_bytes)
                    with wave.open(io.BytesIO(wav_16k), "rb") as wf2:
                        pcm_raw = wf2.readframes(wf2.getnframes())
                else:
                    pcm_raw = wf.readframes(wf.getnframes())
        usable = len(pcm_raw) - (len(pcm_raw) % 2)
        return np.frombuffer(pcm_raw[:usable], dtype=np.int16).astype(np.float32) / 32768.0

    def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        wav_bytes = ensure_wav_bytes(audio_bytes, sample_rate=sample_rate)
        if self._stt_fn is not None:
            return (self._stt_fn(wav_bytes) or "").strip()

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("STT unavailable: install faster-whisper (see requirements-voice.txt).") from exc

        if self._whisper_model is None:
            model_name = os.getenv("JELLY_STT_MODEL", "base.en")
            self._whisper_model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=4)

        import numpy as np

        audio_f32 = self._wav_to_float32_16k(wav_bytes)
        if len(audio_f32) < 6400: # < 0.4s
            return ""
        # Balanced loudness gate: ignore quiet room hiss/fan while reliably catching clear speech at normal distance
        rms = float(np.sqrt(np.mean(audio_f32 ** 2)))
        peak = float(np.max(np.abs(audio_f32)))
        if rms < 0.010 or peak < 0.055:
            return ""

        # Gentle peak normalization for INMP441 mic so quiet/medium distance English speech decodes cleanly
        if 0.055 <= peak < 0.55:
            gain = min(6.0, 0.55 / peak)
            audio_f32 = np.clip(audio_f32 * gain, -1.0, 1.0).astype(np.float32)

        segments, _ = self._whisper_model.transcribe(
            audio_f32,
            beam_size=1,
            language="en",
            initial_prompt=_CAMPUS_WHISPER_PROMPT,
            vad_filter=True,
            vad_parameters={"min_speech_duration_ms": 180, "min_silence_duration_ms": 350, "threshold": 0.48},
            condition_on_previous_text=False,
        )
        kept = []
        for seg in segments:
            txt = (seg.text or "").strip()
            if not txt:
                continue
            if getattr(seg, "no_speech_prob", 0.0) > 0.65:
                continue
            if getattr(seg, "avg_logprob", 0.0) < -1.15:
                continue
            if getattr(seg, "compression_ratio", 1.0) > 2.4:
                continue
            kept.append(txt)
        final_text = normalize_campus_transcript(" ".join(kept).strip())
        return final_text if is_clear_transcript(final_text) else ""

    # ── TTS ────────────────────────────────────────────────────────────────
    def _find_kokoro_files(self) -> Optional[Tuple[Path, Path]]:
        kdir = Path(os.getenv("JELLY_KOKORO_DIR", str(Path.home() / ".local" / "share" / "kokoro_onnx")))
        model = kdir / "kokoro-v1.0.int8.onnx"
        voices = kdir / "voices-v1.0.bin"
        if model.exists() and voices.exists():
            return model, voices
        return None

    def _find_piper_model(self) -> Optional[Path]:
        env_path = os.getenv("JELLY_PIPER_MODEL", "").strip()
        if env_path and Path(env_path).exists():
            return Path(env_path)
        search_dirs = [
            Path.home() / ".local" / "share" / "piper_voices",
            Path(__file__).resolve().parent.parent / "data" / "piper_voices",
        ]
        for d in search_dirs:
            if d.is_dir():
                models = sorted(d.glob("*.onnx"))
                if models:
                    return models[0]
        return None

    def synthesize_and_cache(self, text: str) -> Optional[str]:
        clean = (text or "").strip()
        if not clean:
            return None
        try:
            wav_bytes = self.synthesize_wav(clean)
        except Exception:
            return None
        if not wav_bytes:
            return None
        tts_id = uuid.uuid4().hex[:10]
        self._put_lru(self._tts_cache, tts_id, wav_bytes)
        return tts_id

    def get_cached_tts_wav(self, tts_id: str) -> Optional[bytes]:
        return self._tts_cache.get(tts_id)

    def get_cached_prompt_audio(self, text: str = NEXT_QUESTION_PROMPT, fps: int = 12) -> Optional[Tuple[bytes, str]]:
        """Synthesize short reusable cues (e.g. 'Please ask your next question.') once and cache WAV + lips."""
        key = f"{text}|{fps}"
        cached = self._prompt_cache.get(key)
        if cached is not None:
            return cached
        try:
            wav_bytes = self.synthesize_wav(text)
            if not wav_bytes:
                return None
            lips = compute_lipsync_timeline(wav_bytes, fps=fps)
            self._prompt_cache[key] = (wav_bytes, lips)
            return wav_bytes, lips
        except Exception:
            return None

    def start_wav_playback_process(self, wav_bytes: bytes) -> Optional[Tuple[subprocess.Popen, str]]:
        """Spawn non-blocking Pi speaker playback (Bluetooth / PipeWire / ALSA) and return (proc, tmp_path)."""
        import tempfile

        player = shutil.which("pw-play") or shutil.which("paplay") or shutil.which("aplay")
        if not player or not wav_bytes:
            return None
        fd, tmp_path = tempfile.mkstemp(prefix="jelly_tts_", suffix=".wav")
        os.close(fd)
        Path(tmp_path).write_bytes(wav_bytes)
        proc = subprocess.Popen([player, tmp_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return proc, tmp_path

    @staticmethod
    def _cleanup_playback(proc: Optional[subprocess.Popen], tmp_path: Optional[str]) -> None:
        if proc is not None:
            try:
                proc.wait(timeout=120)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def play_wav_on_pi_speaker(self, wav_bytes: bytes) -> bool:
        """Play WAV asynchronously on Pi default output (Bluetooth / PipeWire / ALSA)."""
        import threading

        started = self.start_wav_playback_process(wav_bytes)
        if not started:
            return False
        proc, tmp_path = started
        threading.Thread(target=self._cleanup_playback, args=(proc, tmp_path), daemon=True).start()
        return True

    def stream_sentences_pi_audio(
        self,
        sentence_q: Any,
        fps: int = 12,
    ) -> Iterator[Dict[str, Any]]:
        """
        Pre-synthesize sentences from `sentence_q` (terminated by None), play them
        sequentially on Pi Bluetooth speaker with zero overlap, and yield lip-sync
        events immediately when each sentence starts playing.
        """
        import queue
        import threading

        synth_q: queue.Queue = queue.Queue(maxsize=4)

        def _synth_worker() -> None:
            while True:
                item = sentence_q.get()
                if item is None:
                    synth_q.put(None)
                    break
                text = clean_text_for_tts(item)
                if not text:
                    continue
                try:
                    wav_bytes = self.synthesize_wav(text)
                    lips = compute_lipsync_timeline(wav_bytes, fps=fps)
                    synth_q.put((text, wav_bytes, lips))
                except Exception:
                    continue

        threading.Thread(target=_synth_worker, daemon=True).start()

        prev_proc: Optional[subprocess.Popen] = None
        prev_path: Optional[str] = None
        try:
            while True:
                ready = synth_q.get()
                if ready is None:
                    break
                text, wav_bytes, lips = ready
                if prev_proc is not None:
                    self._cleanup_playback(prev_proc, prev_path)
                    prev_proc, prev_path = None, None
                started = self.start_wav_playback_process(wav_bytes)
                if started:
                    prev_proc, prev_path = started
                yield {
                    "event": "speak",
                    "playing_on_pi": started is not None,
                    "fps": fps,
                    "lips": lips,
                    "duration_ms": int(len(lips) * 1000 / max(1, fps)),
                    "text": text,
                }
        finally:
            if prev_proc is not None:
                self._cleanup_playback(prev_proc, prev_path)

    def synthesize_wav(self, text: str) -> bytes:
        if self._tts_fn is not None:
            return ensure_wav_bytes(self._tts_fn(text))

        # 1. Preferred: Kokoro-82M int8 ONNX (Indian-English female #4: 60% hf_beta + 40% bf_isabella)
        kfiles = self._find_kokoro_files()
        if kfiles is not None:
            try:
                import numpy as np
                from kokoro_onnx import Kokoro

                if self._kokoro is None:
                    self._kokoro = Kokoro(str(kfiles[0]), str(kfiles[1]))
                    v1 = os.getenv("JELLY_KOKORO_VOICE_A", "hf_beta")
                    v2 = os.getenv("JELLY_KOKORO_VOICE_B", "bf_isabella")
                    w1 = float(os.getenv("JELLY_KOKORO_WEIGHT_A", "0.60"))
                    self._kokoro_style = w1 * self._kokoro.get_voice_style(v1) + (1.0 - w1) * self._kokoro.get_voice_style(v2)
                speed = float(os.getenv("JELLY_KOKORO_SPEED", "0.93"))
                lang = os.getenv("JELLY_KOKORO_LANG", "en-gb")
                samples, sr = self._kokoro.create(text, voice=self._kokoro_style, speed=speed, lang=lang)
                pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
                return self._resample_wav_16k(pcm16_to_wav(pcm.tobytes(), sample_rate=int(sr), channels=1))
            except Exception:
                pass

        # 2. Fallback: Piper offline neural TTS
        model_path = self._find_piper_model()
        if model_path is not None:
            try:
                from piper.voice import PiperVoice

                if self._piper_voice is None:
                    self._piper_voice = PiperVoice.load(str(model_path))
                pcm_chunks: list[bytes] = []
                sr = getattr(getattr(self._piper_voice, "config", None), "sample_rate", 22050)
                if hasattr(self._piper_voice, "synthesize_stream_raw"):
                    for c in self._piper_voice.synthesize_stream_raw(text):
                        pcm_chunks.append(c)
                else:
                    for c in self._piper_voice.synthesize(text):
                        pcm_chunks.append(getattr(c, "audio_int16_bytes", b"") or bytes(c))
                raw_wav = pcm16_to_wav(b"".join(pcm_chunks), sample_rate=sr, channels=1)
                return self._resample_wav_16k(raw_wav)
            except Exception:
                pass

        # 2. Fallback: espeak-ng -> 16 kHz mono WAV via ffmpeg
        espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        if espeak:
            proc = subprocess.run([espeak, "-s", "155", "--stdout", text], capture_output=True, timeout=15, check=False)
            if proc.returncode == 0 and proc.stdout:
                return self._resample_wav_16k(proc.stdout)

        raise RuntimeError("No TTS voice available (place Piper .onnx in ~/.local/share/piper_voices/ or install espeak-ng).")

    def _resample_wav_16k(self, wav_bytes: bytes) -> bytes:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return wav_bytes
        proc = subprocess.run(
            [ffmpeg, "-loglevel", "error", "-i", "pipe:0", "-f", "wav", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", "pipe:1"],
            input=wav_bytes,
            capture_output=True,
            timeout=15,
            check=False,
        )
        return proc.stdout if (proc.returncode == 0 and proc.stdout) else wav_bytes
