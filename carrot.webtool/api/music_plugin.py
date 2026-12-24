"""
Low-latency Music Plugin for Jelly (Pi 5 Bluetooth speaker).
- Zero LLM overhead (fast regex intent)
- Local offline folder support (~/jelly_music) for instant 0ms playback
- Cached fast yt-dlp resolver (`-f bestaudio -g` instead of full `-J` dump)
- Direct `mpv --no-video` playback with `ffmpeg -> pw-play/paplay/aplay` fallback
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from api.voice_video import is_safe_media_url

MUSIC_PLAY_RE = re.compile(
    r"\b(?:play|listen(?:\s+to)?|stream|start|put\s+on|baja(?:o|na| do)?|sun(?:ao|na)?|chala(?:o|na| do)?)\b"
    r".*\b(?:music|song|songs|track|audio|gaana|gana|bhajan|podcast|tune|lofi|lo-fi|beats?)\b"
    r"|\b(?:music|song|songs|track|gaana|gana)\b"
    r".*\b(?:play|listen|stream|start|baja(?:o|na| do)?|sun(?:ao|na)?|chala(?:o|na| do)?)\b",
    re.IGNORECASE,
)

MUSIC_STOP_RE = re.compile(
    r"\b(?:stop|pause|close|cancel|end|quit|turn\s+off|shut\s+off)\s+"
    r"(?:this\s+|the\s+|my\s+)?(?:music|song|track|audio|gaana|gana|playback)\b"
    r"|\b(?:music|song|gaana|gana)\s+(?:band(?:\s+karo)?|roko|off|stop)\b",
    re.IGNORECASE,
)

_MUSIC_STRIP_WORDS_RE = re.compile(
    r"\b(?:please|can|could|would|will|want|like|give|let|us|you|your|for|me|my|some|any|something|good|nice|"
    r"jelly|hey|hi|ok|okay|play|listen|to|stream|start|put|on|a|an|the|it|this|that|"
    r"music|song|songs|track|audio|gaana|gana|bajao|baja|sunao|suna|chala|chalao|do|karo)\b",
    re.IGNORECASE,
)

_LOCAL_AUDIO_EXTS = (".mp3", ".m4a", ".wav", ".ogg", ".flac", ".opus")
_URL_CACHE_TTL_SEC = 4 * 3600  # YouTube direct audio URLs stay valid ~5-6h


def _clean_title(title: Optional[str], fallback: str = "your song") -> str:
    t = re.sub(r"\s+", " ", (title or "").strip())
    t = re.sub(r"\s*[\(\[]\s*(?:official|hd|4k|lyric|lyrics|audio|video|full\s+video)[^\)\]]*[\)\]]\s*", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+", " ", t).strip(" -|:,.")
    return (t[:60] if len(t) > 60 else t) or fallback


def detect_music_intent(message: str) -> Tuple[bool, Optional[str]]:
    """Return (is_music_request, search_topic). Explicit video requests stay with video handler."""
    text = (message or "").strip()
    if not text or not MUSIC_PLAY_RE.search(text):
        return False, None
    if re.search(r"\b(?:video|youtube|clip|movie|reel|on\s+(?:screen|display))\b", text, re.IGNORECASE):
        return False, None
    cleaned = _MUSIC_STRIP_WORDS_RE.sub(" ", text)
    topic = re.sub(r"\s+", " ", cleaned).strip(" ?.!:,")
    if len(topic) < 3:
        topic = "relaxing instrumental music"
    return True, topic


def detect_music_stop_intent(message: str) -> bool:
    """Return True when the user explicitly asks to stop/pause music."""
    return bool(MUSIC_STOP_RE.search((message or "").strip()))


class MusicPlugin:
    """Fast, thread-safe music playback plugin for Raspberry Pi Bluetooth speaker."""

    def __init__(
        self,
        resolver_fn: Optional[Callable[[str], Optional[Dict[str, str]]]] = None,
        local_dir: Optional[Path] = None,
        cache_path: Optional[Path] = None,
    ) -> None:
        self._resolver_fn = resolver_fn
        self._local_dir = local_dir or (Path.home() / "jelly_music")
        self._cache_path = cache_path or (Path.home() / ".cache" / "jelly_music" / "url_cache.json")
        self._lock = threading.Lock()
        self._procs: list[subprocess.Popen] = []
        self._current_title: Optional[str] = None
        self._current_source: Optional[str] = None
        self._started_at: float = 0.0
        self._url_cache: Dict[str, Dict[str, Any]] = self._load_cache()

    def _load_cache(self) -> Dict[str, Dict[str, Any]]:
        try:
            if self._cache_path.is_file():
                data = json.loads(self._cache_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
        return {}

    def _save_cache(self) -> None:
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            # Keep most recent 64 tracks
            if len(self._url_cache) > 64:
                items = sorted(self._url_cache.items(), key=lambda kv: kv[1].get("ts", 0), reverse=True)[:64]
                self._url_cache = dict(items)
            self._cache_path.write_text(json.dumps(self._url_cache), encoding="utf-8")
        except Exception:
            pass

    @staticmethod
    def _find_ytdlp() -> Optional[str]:
        import sys
        found = shutil.which("yt-dlp")
        if found:
            return found
        cand = Path(sys.executable).resolve().parent / "yt-dlp"
        return str(cand) if cand.is_file() else None

    def _find_local_track(self, topic: str) -> Optional[Dict[str, str]]:
        if not self._local_dir.is_dir():
            return None
        tokens = [t for t in re.sub(r"[^a-z0-9\s]", " ", topic.lower()).split() if len(t) >= 2]
        if not tokens:
            return None
        best_path: Optional[Path] = None
        best_score = 0
        for p in sorted(self._local_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in _LOCAL_AUDIO_EXTS:
                continue
            stem = p.stem.lower()
            score = sum(1 for t in tokens if t in stem)
            if score > best_score:
                best_score = score
                best_path = p
        if best_path and best_score >= 1:
            return {"title": _clean_title(best_path.stem), "url": str(best_path), "source": "local"}
        return None

    def resolve_track(self, topic: str) -> Optional[Dict[str, str]]:
        """Resolve track via local offline folder -> TTL URL cache -> fast `yt-dlp -f bestaudio -g`."""
        q = re.sub(r"\s+", " ", (topic or "").strip())
        if not q:
            return None
        if self._resolver_fn is not None:
            return self._resolver_fn(q)

        # 1. Instant local offline match (0ms)
        local_hit = self._find_local_track(q)
        if local_hit:
            return local_hit

        # 2. Cached direct stream URL (<0.2s repeat start)
        key = q.lower()
        now = time.time()
        with self._lock:
            cached = self._url_cache.get(key)
        if cached and (now - float(cached.get("ts", 0))) < _URL_CACHE_TTL_SEC:
            u = str(cached.get("url") or "")
            if is_safe_media_url(u):
                return {"title": str(cached.get("title") or _clean_title(q)), "url": u, "source": "cache"}

        # 3. Fast audio-only yt-dlp resolve (~2x faster than full -J dump)
        ytdlp = self._find_ytdlp()
        if not ytdlp:
            return None
        try:
            proc = subprocess.run(
                [
                    ytdlp,
                    "--no-playlist",
                    "--no-warnings",
                    "--force-ipv4",
                    "--socket-timeout",
                    "6",
                    "-f",
                    "bestaudio[ext=m4a]/bestaudio",
                    "--print",
                    "title",
                    "--print",
                    "url",
                    f"ytsearch1:{q}",
                ],
                capture_output=True,
                text=True,
                timeout=14,
                check=False,
            )
            lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
            if len(lines) >= 2 and is_safe_media_url(lines[1]):
                title = _clean_title(lines[0], fallback=_clean_title(q))
                url = lines[1]
                with self._lock:
                    self._url_cache[key] = {"title": title, "url": url, "ts": now}
                    self._save_cache()
                return {"title": title, "url": url, "source": "yt-dlp"}
        except Exception as exc:
            print(f"[MUSIC_RESOLVE_ERR] {exc}")
        return None

    def _alive(self) -> bool:
        return any(p.poll() is None for p in self._procs)

    def status(self) -> Dict[str, Any]:
        with self._lock:
            alive = self._alive()
            return {
                "playing": alive,
                "title": self._current_title if alive else None,
                "source": self._current_source if alive else None,
                "elapsed_sec": int(time.time() - self._started_at) if (alive and self._started_at) else 0,
            }

    def stop(self) -> int:
        with self._lock:
            procs = list(self._procs)
            self._procs.clear()
            self._current_title = None
            self._current_source = None
            self._started_at = 0.0
        stopped = 0
        for p in procs:
            try:
                if p.poll() is None:
                    try:
                        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                    except Exception:
                        p.kill()
                    p.wait(timeout=1.5)
                    stopped += 1
            except Exception:
                pass
        return stopped

    def start_playback(self, track: Dict[str, str], max_seconds: int = 1800) -> bool:
        """Start audio playback directly on Pi Bluetooth speaker (prefers mpv, falls back to ffmpeg+pw-play/aplay)."""
        self.stop()
        media_url = str(track.get("url") or "").strip()
        if not media_url:
            return False
        is_local = track.get("source") == "local" or os.path.isfile(media_url)
        if not is_local and not is_safe_media_url(media_url):
            return False

        mpv = shutil.which("mpv")
        new_procs: list[subprocess.Popen] = []
        try:
            if mpv:
                cmd = [
                    mpv,
                    "--no-video",
                    "--really-quiet",
                    "--no-terminal",
                    "--cache-secs=2",
                    "--demuxer-readahead-secs=2",
                    "--audio-buffer=0.2",
                    media_url,
                ]
                new_procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=None, start_new_session=True))
            else:
                ffmpeg = shutil.which("ffmpeg")
                player = shutil.which("pw-play") or shutil.which("paplay") or shutil.which("aplay")
                if not ffmpeg or not player:
                    return False
                fcmd = [ffmpeg, "-loglevel", "error", "-probesize", "256k", "-analyzeduration", "500000"]
                if not is_local:
                    fcmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "2"]
                fcmd += ["-i", media_url, "-t", str(max_seconds), "-vn", "-f", "wav", "-ac", "1", "-ar", "22050", "pipe:1"]
                ff_proc = subprocess.Popen(fcmd, stdout=subprocess.PIPE, stderr=None, start_new_session=True)
                play_args = [player, "-"] if os.path.basename(player) != "aplay" else [player, "-q", "-"]
                pl_proc = subprocess.Popen(play_args, stdin=ff_proc.stdout, stdout=subprocess.DEVNULL, stderr=None, start_new_session=True)
                if ff_proc.stdout is not None:
                    ff_proc.stdout.close()
                new_procs.extend([ff_proc, pl_proc])
        except Exception as exc:
            print(f"[MUSIC_PLAY_ERR] {exc}")
            for p in new_procs:
                try:
                    p.kill()
                except Exception:
                    pass
            return False

        with self._lock:
            self._procs = new_procs
            self._current_title = track.get("title") or "Music"
            self._current_source = track.get("source") or "online"
            self._started_at = time.time()
        return True
