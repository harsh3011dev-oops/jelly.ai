"""
Dedicated Media Agent for Jelly: handles video streaming (ESP32 TFT + Pi BT audio),
music-only playback (Pi BT speaker), stop/pause controls, and clean natural responses.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from api.voice_video import (
    MUSIC_STOPPED_PROMPT,
    VIDEO_STOPPED_PROMPT,
    VoiceVideoService,
    detect_video_intent,
    detect_video_stop_intent,
    extract_wake_command,
    is_safe_media_url,
)

MUSIC_PLAY_RE = re.compile(
    r"\b(?:play|listen(?:\s+to)?|stream|start|put\s+on|baja(?:o|na| do)?|sun(?:ao|na)?|chala(?:o|na| do)?)\b"
    r".*\b(?:music|song|songs|track|audio|gaana|gana|bhajan|podcast|tune|lofi|lo-fi|beats?)\b"
    r"|\b(?:music|song|songs|track|gaana|gana)\b"
    r".*\b(?:play|listen|stream|start|baja(?:o|na| do)?|sun(?:ao|na)?|chala(?:o|na| do)?)\b",
    re.IGNORECASE,
)

MEDIA_STATUS_RE = re.compile(
    r"^\s*(?:what|which)\s+(?:song|music|video|track)?\s*(?:is|'s)?\s*(?:currently\s+)?playing\b"
    r"|\bcurrently\s+playing\b",
    re.IGNORECASE,
)

MEDIA_CAPABILITY_RE = re.compile(
    r"^\s*(?:can|could|do|will|would)\s+you\s+(?:play|stream|show|open|stop|pause)\s+(?:a\s+|any\s+|some\s+)?(?:music|songs?|videos?|movies?|clips?|youtube)\s*\??\s*$",
    re.IGNORECASE,
)

MEDIA_HELP_RE = re.compile(
    r"\b(?:what\s+(?:are\s+)?(?:your\s+)?(?:media\s+)?commands|list\s+(?:all\s+)?commands|"
    r"help\s+with\s+(?:music|video)|what\s+can\s+you\s+play|media\s+help|commands\s+list)\b",
    re.IGNORECASE,
)

BARE_PLAY_RE = re.compile(
    r"^\s*(?:please\s+)?play\s+(?!the\s+game|chess|cricket|football|with\s+me)(.+)$",
    re.IGNORECASE,
)

MEDIA_COMMANDS_CATALOG = (
    "Jelly's basic media commands:\n"
    "- Play Video: 'play video <topic>', 'watch <topic>', 'show youtube <topic>', or paste a video URL.\n"
    "- Play Music: 'play song <name>', 'play music <name>', 'play <song>', 'gana bajao'.\n"
    "- Stop / Pause: 'stop', 'stop video', 'stop the video', 'stop music', 'pause', 'band karo', 'roko'.\n"
    "- Now Playing: 'what is playing', 'which song is playing'.\n"
    "- Help: 'what commands do you have', 'what can you play'.\n"
    "During active video or music playback, Jelly ignores background lyrics/dialogue and only listens for 'Jelly please stop video' (or 'Jelly stop music')."
)

_MUSIC_STRIP_WORDS_RE = re.compile(
    r"\b(?:please|can|could|would|will|want|like|give|let|us|you|your|for|me|my|some|any|something|good|nice|"
    r"jelly|hey|hi|ok|okay|play|listen|to|stream|start|put|on|a|an|the|it|this|that|"
    r"music|song|songs|track|audio|gaana|gana|bajao|baja|sunao|suna|chala|chalao|do|karo)\b",
    re.IGNORECASE,
)


@dataclass
class MediaActionResult:
    handled: bool
    route: str = ""
    answer: str = ""
    action: Optional[Dict[str, Any]] = None
    frames_url: Optional[str] = None
    audio_url: Optional[str] = None
    media_type: Optional[str] = None  # "video" | "music" | None
    title: Optional[str] = None


def _clean_title(title: Optional[str], fallback: str = "your media") -> str:
    t = re.sub(r"\s+", " ", (title or "").strip())
    t = re.sub(r"https?://\S+", "", t).strip(" -|:,.")
    if not t:
        return fallback
    # Trim noisy YouTube suffix tags for natural TTS readout
    t = re.sub(r"\s*[\(\[]\s*(?:official|hd|4k|lyric|lyrics|audio|video|full\s+video)[^\)\]]*[\)\]]\s*", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+", " ", t).strip(" -|:,.")
    return (t[:64] if len(t) > 64 else t) or fallback


def detect_music_intent(message: str) -> Tuple[bool, Optional[str]]:
    """Return (is_music_request, search_topic)."""
    text = (message or "").strip()
    if not text or not MUSIC_PLAY_RE.search(text):
        return False, None
    # Explicit video requests take precedence
    if re.search(r"\b(?:video|youtube|clip|movie|reel|on\s+(?:screen|display))\b", text, re.IGNORECASE):
        return False, None
    cleaned = _MUSIC_STRIP_WORDS_RE.sub(" ", text)
    topic = re.sub(r"\s+", " ", cleaned).strip(" ?.!:,")
    if len(topic) < 3:
        topic = "relaxing instrumental music"
    return True, topic


def detect_media_status_intent(message: str) -> bool:
    return bool(MEDIA_STATUS_RE.search((message or "").strip()))


_MEDIA_HINT_RE = re.compile(
    r"\b(?:play|song|songs|music|video|videos|movie|clip|youtube|bored|mood|vibe|vibes|chill|lofi|lo-fi|relax(?:ing)?|study(?:ing)?|workout|party|"
    r"sleep|ambient|background|tutorial|documentary|trailer|podcast|playlist|radio|"
    r"watch|listen|hear|stream|turn\s+(?:it|that|this)\s+off|shut\s+(?:it|that|this)\s+off|"
    r"be\s+quiet|silence|dekhna|sunna|bajao|baja|gaana|gana|chala(?:o|na)?|roko|band)\b",
    re.IGNORECASE,
)

_LLM_PLAN_PROMPT = (
    "You are Jelly's Media Command Router. Classify the user request into STRICT JSON only:\n"
    '{"action": "PLAY_VIDEO"|"PLAY_MUSIC"|"STOP"|"STATUS"|"NONE", "query": "<short YouTube search query or empty>"}\n'
    "Rules:\n"
    "- PLAY_VIDEO: user wants to watch/stream a video, tutorial, documentary, trailer, or visual clip.\n"
    "- PLAY_MUSIC: user wants to listen to music, song, lo-fi, study beats, mood audio, or podcast.\n"
    "- STOP: user wants to stop/pause/turn off/silence currently playing video or music.\n"
    "- STATUS: user asks what is currently playing.\n"
    "- NONE: normal question, greeting, college info, news, math, or web search.\n"
    "Output JSON ONLY, no extra text.\n"
)


class MediaAgent:
    """Owns video streaming and music playback state, subprocesses, and friendly replies."""

    def __init__(self, voice_service: VoiceVideoService) -> None:
        self.voice = voice_service
        self._lock = threading.Lock()
        self._current_type: Optional[str] = None  # "video" | "music" | None
        self._current_title: Optional[str] = None
        self._current_url: Optional[str] = None
        self._started_at: float = 0.0

    def _alive_procs(self) -> bool:
        procs = getattr(self.voice, "_active_video_procs", None)
        if not procs:
            return False
        alive = False
        for p in list(procs):
            try:
                if p.poll() is None:
                    alive = True
            except Exception:
                pass
        return alive

    def is_playing(self) -> bool:
        with self._lock:
            return self._alive_procs()

    def current_status(self) -> Dict[str, Any]:
        with self._lock:
            alive = self._alive_procs()
            return {
                "playing": alive,
                "media_type": self._current_type,
                "title": self._current_title,
                "url": self._current_url,
                "elapsed_sec": int(time.time() - self._started_at) if (alive and self._started_at) else 0,
            }

    def set_now_playing(self, media_type: str, title: str, url: Optional[str] = None) -> None:
        with self._lock:
            self._current_type = media_type
            self._current_title = _clean_title(title, fallback=media_type)
            self._current_url = url
            self._started_at = time.time()

    def clear_state(self) -> Optional[str]:
        with self._lock:
            prev_type = self._current_type
            self._current_type = None
            self._current_title = None
            self._current_url = None
            self._started_at = 0.0
            return prev_type

    def detect_stop(self, text: str) -> bool:
        if detect_video_stop_intent(text):
            return True
        return bool(
            re.search(
                r"\b(?:stop|pause|cancel|close|end|quit)\s+(?:this\s+|the\s+|my\s+)?(?:music|song|track|audio|gaana|gana)\b"
                r"|\b(?:music|song|gaana|gana)\s+(?:band\s+karo|roko|off)\b",
                (text or "").strip(),
                re.IGNORECASE,
            )
        )

    def detect_wake_stop(self, text: str) -> bool:
        """
        Strict stop check for active video/music playback:
        requires the wake word ('Jelly') PLUS a stop/pause command
        (e.g. 'Jelly please stop video', 'Jelly stop the video', 'Jelly stop music').
        Prevents song lyrics or movie dialogue saying 'stop' from interrupting playback.
        """
        raw = (text or "").strip()
        if not raw:
            return False
        has_wake, stripped = extract_wake_command(raw)
        if not has_wake:
            return False
        if self.detect_stop(stripped):
            return True
        return bool(
            re.search(
                r"\b(?:stop|pause|close|cancel|end|quit|band\s+karo|roko)\b",
                stripped,
                re.IGNORECASE,
            )
            and re.search(
                r"\b(?:video|music|song|track|audio|stream|playback|playing|gaana|gana|it|this|that)\b",
                stripped,
                re.IGNORECASE,
            )
        )

    def stop_all(self) -> Tuple[int, str]:
        stopped = self.voice.stop_active_video()
        prev_type = self.clear_state()
        if prev_type == "music":
            return stopped, MUSIC_STOPPED_PROMPT
        return stopped, VIDEO_STOPPED_PROMPT

    def _start_music_on_pi(
        self,
        source_url: str,
        pre_audio_url: Optional[str] = None,
        http_headers: Optional[Dict[str, str]] = None,
        max_seconds: int = 1800,
    ) -> bool:
        """Start audio-only playback directly on the Pi Bluetooth speaker."""
        ffmpeg = shutil.which("ffmpeg")
        player = shutil.which("pw-play") or shutil.which("paplay") or shutil.which("aplay")
        if not ffmpeg or not player:
            return False
        aud_src = pre_audio_url
        if not aud_src:
            v_url, a_url = self.voice.resolve_media_streams(source_url)
            aud_src = a_url or v_url
        if not aud_src or not is_safe_media_url(aud_src):
            return False

        ua = (http_headers or {}).get("User-Agent") or "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        acmd = [ffmpeg, "-loglevel", "error", "-re"]
        acmd += self.voice._ffmpeg_input_args(aud_src, user_agent=ua)
        acmd += ["-i", aud_src, "-t", str(max_seconds), "-vn", "-f", "wav", "-ac", "1", "-ar", "22050", "pipe:1"]

        try:
            audio_ff = subprocess.Popen(acmd, stdout=subprocess.PIPE, stderr=None)
            play_args = [player, "-"] if os.path.basename(player) != "aplay" else [player, "-q", "-"]
            audio_play = subprocess.Popen(play_args, stdin=audio_ff.stdout, stdout=subprocess.DEVNULL, stderr=None)
            if audio_ff.stdout is not None:
                audio_ff.stdout.close()
            self.voice._register_video_proc(audio_ff)
            self.voice._register_video_proc(audio_play)
            return True
        except Exception as exc:
            print(f"[MUSIC_ERR] {exc}")
            return False

    def plan_with_llm(self, query: str, llm_adapter: Any) -> Tuple[str, str]:
        """
        Ask the existing local LLM to map indirect/advanced natural phrasing
        to a structured media command: (action, search_query).
        """
        if llm_adapter is None or not query.strip():
            return "NONE", ""
        try:
            prompt = f"{_LLM_PLAN_PROMPT}User: {query.strip()}\nJSON:"
            raw = llm_adapter.generate(prompt, max_tokens=64, temperature=0.0)
            if not raw:
                return "NONE", ""
            m = re.search(r"\{.*?\}", str(raw), re.DOTALL)
            if not m:
                return "NONE", ""
            data = json.loads(m.group(0))
            action = str(data.get("action") or "NONE").strip().upper()
            q = re.sub(r"\s+", " ", str(data.get("query") or "")).strip()[:100]
            if action not in ("PLAY_VIDEO", "PLAY_MUSIC", "STOP", "STATUS", "NONE"):
                return "NONE", ""
            return action, q
        except Exception:
            return "NONE", ""

    def handle_query(
        self,
        query: str,
        *,
        allow_music_playback: bool = True,
        llm_adapter: Any = None,
    ) -> MediaActionResult:
        """
        Inspect a command and handle:
        1) Instant quick commands (stop, status, music, video) with zero LLM latency.
        2) Indirect/advanced commands via the paired local LLM when media hints are present.
        """
        text = (query or "").strip()
        if not text:
            return MediaActionResult(handled=False)

        if self.detect_stop(text):
            stopped, reply = self.stop_all()
            return MediaActionResult(
                handled=True,
                route="VIDEO_STOP",
                answer=reply,
                action={"type": "stop_media", "processes_stopped": stopped},
            )

        if MEDIA_CAPABILITY_RE.search(text):
            return MediaActionResult(
                handled=True,
                route="MEDIA_CAPABILITY",
                answer="Yes! I can play music on the speaker and stream videos on my screen. Say Jelly, followed by play song, play video, pause, stop, or what is playing.",
                action={"type": "capability", "commands": MEDIA_COMMANDS_CATALOG},
            )

        if MEDIA_HELP_RE.search(text):
            return MediaActionResult(
                handled=True,
                route="MEDIA_HELP",
                answer="You can say: play video with a topic, play song with a name, stop, pause, roko, or what is playing.",
                action={"type": "help", "commands": MEDIA_COMMANDS_CATALOG},
            )

        if detect_media_status_intent(text):
            st = self.current_status()
            if st["playing"] and st["title"]:
                kind = "music" if st["media_type"] == "music" else "video"
                return MediaActionResult(
                    handled=True,
                    route="MEDIA_STATUS",
                    answer=f"Currently playing {kind}: {st['title']}.",
                    action={"type": "media_status", **st},
                )
            return MediaActionResult(
                handled=True,
                route="MEDIA_STATUS",
                answer="Nothing is playing right now. Say Jelly to play a song or video.",
                action={"type": "media_status", **st},
            )

        is_music, music_topic = detect_music_intent(text)
        if is_music and music_topic:
            return self._execute_music(music_topic, allow_music_playback=allow_music_playback)

        is_vid, _, _ = detect_video_intent(text)
        if is_vid:
            return self._execute_video(text)

        m_bare = BARE_PLAY_RE.match(text)
        if m_bare:
            bare_topic = re.sub(r"\s+", " ", m_bare.group(1)).strip(" ?.!:,")
            if bare_topic and len(bare_topic) >= 2:
                return self._execute_music(bare_topic, allow_music_playback=allow_music_playback)

        # Tier 2: paired local LLM interprets advanced / indirect media commands
        if llm_adapter is not None and _MEDIA_HINT_RE.search(text):
            llm_action, llm_topic = self.plan_with_llm(text, llm_adapter)
            if llm_action == "STOP":
                stopped, reply = self.stop_all()
                return MediaActionResult(
                    handled=True,
                    route="VIDEO_STOP",
                    answer=reply,
                    action={"type": "stop_media", "processes_stopped": stopped, "planned_by": "llm"},
                )
            if llm_action == "STATUS":
                st = self.current_status()
                ans = (
                    f"Currently playing {st['media_type']}: {st['title']}."
                    if (st["playing"] and st["title"])
                    else "Nothing is playing right now. Say Jelly to play a song or video."
                )
                return MediaActionResult(
                    handled=True,
                    route="MEDIA_STATUS",
                    answer=ans,
                    action={"type": "media_status", "planned_by": "llm", **st},
                )
            if llm_action == "PLAY_MUSIC" and llm_topic:
                return self._execute_music(llm_topic, allow_music_playback=allow_music_playback)
            if llm_action == "PLAY_VIDEO" and llm_topic:
                return self._execute_video(f"play video {llm_topic}")

        return MediaActionResult(handled=False)

    def _execute_music(self, music_topic: str, *, allow_music_playback: bool) -> MediaActionResult:
        self.voice.stop_active_video()
        _, vid, target_url, err_msg = self.voice.resolve_video_query(f"play video {music_topic}")
        if not vid or not target_url:
            return MediaActionResult(
                handled=True,
                route="MUSIC_NOT_FOUND",
                answer=err_msg or "I could not find that song right now.",
                action={"type": "open_url", "status": "not_found"},
            )
        entry = self.voice.get_video(vid) or {}
        title = _clean_title(entry.get("title") or music_topic, fallback="your song")
        started = False
        if allow_music_playback:
            started = self._start_music_on_pi(
                target_url,
                pre_audio_url=entry.get("audio_url"),
                http_headers=entry.get("headers"),
            )
        self.set_now_playing("music", title, target_url)
        reply = f"Playing {title}." if started else f"Found {title}. Ready to stream."
        return MediaActionResult(
            handled=True,
            route="MUSIC_PLAY",
            answer=reply,
            media_type="music",
            title=title,
            audio_url=f"/v1/video/audio?id={vid}",
            action={
                "type": "play_music",
                "id": vid,
                "title": title,
                "url": target_url,
                "audio_url": f"/v1/video/audio?id={vid}",
                "playing_on_pi": started,
            },
        )

    def _execute_video(self, query_text: str) -> MediaActionResult:
        self.voice.stop_active_video()
        _, vid, target_url, err_msg = self.voice.resolve_video_query(query_text)
        if not vid or not target_url:
            return MediaActionResult(
                handled=True,
                route="VIDEO_LINK",
                answer="I could not find a playable video for that request.",
                action={"type": "open_url", "status": "not_found"},
            )
        entry = self.voice.get_video(vid) or {}
        title = _clean_title(entry.get("title"), fallback="your video")
        self.set_now_playing("video", title, target_url)
        frames_url = f"/v1/video/frames?id={vid}&fps=12&audio=pi"
        audio_url = f"/v1/video/audio?id={vid}"
        return MediaActionResult(
            handled=True,
            route="VIDEO_LINK",
            answer=f"Playing {title}.",
            media_type="video",
            title=title,
            frames_url=frames_url,
            audio_url=audio_url,
            action={
                "type": "play_video",
                "id": vid,
                "title": title,
                "url": target_url,
                "frames_url": frames_url,
                "audio_url": audio_url,
            },
        )
