"""
PROJECT NOVA - FastAPI Service for PIET Robot UI & Voice Agent Teams (WP8)
===========================================================================
Endpoints:
- POST /v1/chat
- POST /v1/chat/stream (SSE)
- GET  /health
- POST /v1/session/reset
"""

import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.dashboard_html import DASHBOARD_HTML
from api.music_plugin import MusicPlugin, detect_music_intent, detect_music_stop_intent
from api.voice_video import (
    NEXT_QUESTION_PROMPT,
    VoiceVideoService,
    clean_text_for_tts,
    compute_lipsync_timeline,
    detect_jelly_stop_it,
    is_safe_media_url,
    split_ready_tts_chunks,
    wav_to_pcm16,
)
from config import settings
from main import NovaOrchestrator
from safety import SentenceStreamFilter


class ChatRequest(BaseModel):
    session_id: str = Field(default="default")
    message: str
    want_tts: bool = Field(default=False)


class ChatResponse(BaseModel):
    answer: str
    route: str
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    blocked: bool = False
    latency_ms: int = 0
    truth_state: str = "VERIFIED"
    model_version: str = settings.MODEL_VERSION
    data_version: str = settings.DATA_VERSION
    action: Optional[Dict[str, Any]] = None
    video_id: Optional[str] = None
    video_frames_url: Optional[str] = None
    video_audio_url: Optional[str] = None
    tts_audio_url: Optional[str] = None
    tts_pcm_url: Optional[str] = None
    tts_pi_play_url: Optional[str] = None


class VoiceChatResponse(ChatResponse):
    transcript: str = ""


class ResetRequest(BaseModel):
    session_id: str = Field(default="default")


def _get_free_ram_mb() -> Optional[int]:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb // 1024
    except Exception:
        return None
    return None


def _get_db_chunk_count(db_path: Path) -> int:
    if not db_path.exists():
        return 0
    try:
        conn = sqlite3.connect(str(db_path), timeout=2.0)
        cnt = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        conn.close()
        return int(cnt)
    except Exception:
        return 0


def create_app(
    orchestrator: Optional[NovaOrchestrator] = None,
    voice_service: Optional[VoiceVideoService] = None,
    music_plugin: Optional[MusicPlugin] = None,
) -> FastAPI:
    import collections as _collections
    import datetime as _dt
    import threading as _threading

    app = FastAPI(title="Jelly - PIET Robot NOVA API", version="1.0.0")
    app.state.orchestrator = orchestrator
    app.state.voice_service = voice_service or VoiceVideoService()
    app.state.music_plugin = music_plugin or MusicPlugin()
    app.state.orch_lock = _threading.Lock()
    app.state.event_logs = _collections.deque(maxlen=150)

    def _log(kind: str, msg: str) -> None:
        ts = _dt.datetime.now().strftime("%H:%M:%S")
        app.state.event_logs.append({"ts": ts, "kind": kind, "msg": str(msg)[:240]})

    app.state.log_fn = _log
    _log("SYSTEM", "Jelly API initialized")

    def _prewarm_voice() -> None:
        try:
            app.state.voice_service.get_cached_prompt_audio(NEXT_QUESTION_PROMPT, fps=12)
            _log("VOICE", "Pre-warmed next-question TTS prompt")
        except Exception:
            pass

    _threading.Thread(target=_prewarm_voice, daemon=True).start()

    def get_orch() -> NovaOrchestrator:
        if app.state.orchestrator is None:
            app.state.orchestrator = NovaOrchestrator()
        return app.state.orchestrator

    def get_voice() -> VoiceVideoService:
        return app.state.voice_service

    def get_music() -> MusicPlugin:
        return app.state.music_plugin

    def _run_chat_turn(message: str, want_tts: bool = False) -> ChatResponse:
        orch = get_orch()
        vv = get_voice()
        mp = get_music()
        t0 = time.time()

        if detect_music_stop_intent(message):
            stopped = mp.stop()
            _log("MUSIC", f"Stop requested ({stopped} stopped)")
            answer = f"Music stopped. {NEXT_QUESTION_PROMPT}"
            tts_id = vv.synthesize_and_cache(answer) if want_tts else None
            return ChatResponse(
                answer=answer,
                route="MUSIC_STOP",
                sources=[],
                blocked=False,
                latency_ms=int((time.time() - t0) * 1000),
                truth_state="VERIFIED",
                action={"type": "stop_music", "processes_stopped": stopped},
                tts_audio_url=f"/v1/tts/{tts_id}.wav" if tts_id else None,
                tts_pcm_url=f"/v1/tts/{tts_id}.pcm" if tts_id else None,
                tts_pi_play_url=f"/v1/tts/{tts_id}/play_pi" if tts_id else None,
            )

        is_music, music_topic = detect_music_intent(message)
        if is_music and music_topic:
            track = mp.resolve_track(music_topic)
            latency_ms = int((time.time() - t0) * 1000)
            if track:
                started = mp.start_playback(track)
                _log("MUSIC", f"Playing '{track['title']}' (src={track.get('source')}, ok={started})")
                answer = f"Playing {track['title']}."
                tts_id = vv.synthesize_and_cache(answer) if want_tts else None
                return ChatResponse(
                    answer=answer,
                    route="MUSIC_PLAY",
                    sources=[],
                    blocked=False,
                    latency_ms=latency_ms,
                    truth_state="VERIFIED",
                    action={"type": "play_music", "title": track["title"], "source": track.get("source"), "playing_on_pi": started},
                    tts_audio_url=f"/v1/tts/{tts_id}.wav" if tts_id else None,
                    tts_pcm_url=f"/v1/tts/{tts_id}.pcm" if tts_id else None,
                    tts_pi_play_url=f"/v1/tts/{tts_id}/play_pi" if tts_id else None,
                )
            answer = "I could not find that song right now."
            tts_id = vv.synthesize_and_cache(answer) if want_tts else None
            return ChatResponse(
                answer=answer,
                route="MUSIC_NOT_FOUND",
                sources=[],
                blocked=False,
                latency_ms=latency_ms,
                truth_state="ABSTAIN",
                tts_audio_url=f"/v1/tts/{tts_id}.wav" if tts_id else None,
                tts_pcm_url=f"/v1/tts/{tts_id}.pcm" if tts_id else None,
                tts_pi_play_url=f"/v1/tts/{tts_id}/play_pi" if tts_id else None,
            )

        is_vid, vid, target_url, err_msg = vv.resolve_video_query(message)
        if is_vid:
            latency_ms = int((time.time() - t0) * 1000)
            if vid and target_url:
                frames_url = f"/v1/video/frames?id={vid}"
                audio_url = f"/v1/video/audio?id={vid}"
                answer = f"Playing video on Jelly display from {target_url}."
                tts_id = vv.synthesize_and_cache(answer) if want_tts else None
                return ChatResponse(
                    answer=answer,
                    route="VIDEO_LINK",
                    sources=[{"title": "Video Link", "url": target_url}],
                    blocked=False,
                    latency_ms=latency_ms,
                    truth_state="VERIFIED",
                    action={
                        "type": "play_video",
                        "url": target_url,
                        "video_id": vid,
                        "frames_url": frames_url,
                        "audio_url": audio_url,
                    },
                    video_id=vid,
                    video_frames_url=frames_url,
                    video_audio_url=audio_url,
                    tts_audio_url=f"/v1/tts/{tts_id}.wav" if tts_id else None,
                    tts_pcm_url=f"/v1/tts/{tts_id}.pcm" if tts_id else None,
                    tts_pi_play_url=f"/v1/tts/{tts_id}/play_pi" if tts_id else None,
                )
            answer = err_msg or "I could not open that video link."
            tts_id = vv.synthesize_and_cache(answer) if want_tts else None
            return ChatResponse(
                answer=answer,
                route="VIDEO_LINK",
                sources=[],
                blocked=False,
                latency_ms=latency_ms,
                truth_state="ABSTAIN",
                tts_audio_url=f"/v1/tts/{tts_id}.wav" if tts_id else None,
                tts_pcm_url=f"/v1/tts/{tts_id}.pcm" if tts_id else None,
                tts_pi_play_url=f"/v1/tts/{tts_id}/play_pi" if tts_id else None,
            )

        verified = orch.process_query(message)
        meta = getattr(orch, "last_meta", {}) or {}
        latency_ms = meta.get("latency_ms") or int((time.time() - t0) * 1000)
        route_str = str(meta.get("route") or "UNKNOWN")
        answer = verified.final_text if verified else ""
        spoken_text = clean_text_for_tts(answer)
        display_answer = spoken_text if route_str == "COLLEGE" else answer
        out_sources = [] if route_str == "COLLEGE" else (meta.get("sources") or [])
        tts_id = vv.synthesize_and_cache(spoken_text) if (want_tts and spoken_text) else None
        return ChatResponse(
            answer=display_answer,
            route=route_str,
            sources=out_sources,
            blocked=bool(meta.get("blocked", False)),
            latency_ms=latency_ms,
            truth_state=verified.response_state.value if verified else "ABSTAIN",
            tts_audio_url=f"/v1/tts/{tts_id}.wav" if tts_id else None,
            tts_pcm_url=f"/v1/tts/{tts_id}.pcm" if tts_id else None,
            tts_pi_play_url=f"/v1/tts/{tts_id}/play_pi" if tts_id else None,
        )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard_home() -> HTMLResponse:
        return HTMLResponse(content=DASHBOARD_HTML)

    @app.get("/v1/logs")
    def get_logs(limit: int = Query(default=60, ge=1, le=150)) -> Dict[str, Any]:
        items = list(app.state.event_logs)[-limit:]
        return {"logs": items, "count": len(items)}

    @app.post("/v1/logs/clear")
    def clear_logs() -> Dict[str, Any]:
        app.state.event_logs.clear()
        _log("SYSTEM", "Logs cleared")
        return {"status": "cleared"}

    @app.get("/health")
    def health() -> Dict[str, Any]:
        orch = get_orch()
        disk = shutil.disk_usage(str(settings.BASE_DIR))
        return {
            "status": "ok",
            "llm_backend": settings.LLM_BACKEND,
            "model": settings.SYNTHESIS_MODEL,
            "college_db_available": orch.college_db.is_available(),
            "college_chunks": _get_db_chunk_count(orch.college_db.db_path),
            "india_kb_available": orch.india_db.is_available(),
            "india_kb_chunks": _get_db_chunk_count(orch.india_db.db_path),
            "news_db_available": orch.news_db.is_available(),
            "free_ram_mb": _get_free_ram_mb(),
            "free_disk_gb": round(disk.free / (1024**3), 2),
            "model_version": settings.MODEL_VERSION,
            "data_version": settings.DATA_VERSION,
        }

    @app.post("/v1/chat", response_model=ChatResponse)
    def chat(req: ChatRequest) -> ChatResponse:
        return _run_chat_turn(req.message, want_tts=req.want_tts)

    @app.post("/v1/voice", response_model=VoiceChatResponse)
    async def voice_chat(
        request: Request,
        sample_rate: int = Query(default=16000, ge=8000, le=48000),
        tts: bool = Query(default=True),
    ) -> VoiceChatResponse:
        """Accept raw WAV or s16le PCM bytes from ESP32 mic, run STT -> Jelly -> TTS."""
        vv = get_voice()
        raw_body = await request.body()
        if not raw_body:
            raise HTTPException(status_code=400, detail="Empty audio payload")

        try:
            transcript = vv.transcribe(raw_body, sample_rate=sample_rate)
        except RuntimeError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc

        if not transcript:
            return VoiceChatResponse(
                transcript="",
                answer="I didn't catch that. Could you say it again?",
                route="STT_EMPTY",
                truth_state="ABSTAIN",
            )

        res = _run_chat_turn(transcript, want_tts=tts)
        return VoiceChatResponse(transcript=transcript, **res.model_dump())

    @app.post("/v1/voice/stream")
    async def voice_chat_stream(
        request: Request,
        sample_rate: int = Query(default=16000, ge=8000, le=48000),
        fps: int = Query(default=12, ge=4, le=20),
    ):
        """
        Real-time streaming voice endpoint (NDJSON):
        - Runs STT immediately -> emits `transcript`
        - Streams completed sentences from LLM directly into Kokoro TTS + Pi Bluetooth
          while LLM is still generating the rest of the answer, yielding `speak` + `lips`
          frames per sentence for minimal latency.
        """
        import queue
        import re as _re
        import threading

        vv = get_voice()
        orch = get_orch()
        raw_body = await request.body()
        if not raw_body:
            raise HTTPException(status_code=400, detail="Empty audio payload")

        try:
            transcript = vv.transcribe(raw_body, sample_rate=sample_rate)
        except RuntimeError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc

        def ndjson_gen():
            if not transcript:
                yield json.dumps({"event": "transcript", "text": ""}) + "\n"
                yield json.dumps({"event": "done", "route": "STT_EMPTY", "answer": ""}) + "\n"
                return

            yield json.dumps({"event": "transcript", "text": transcript}) + "\n"
            _log("VOICE", f"Heard: {transcript}")

            mp = get_music()
            if detect_music_stop_intent(transcript):
                mp.stop()
                stop_msg = f"Music stopped. {NEXT_QUESTION_PROMPT}"
                sq_ms: queue.Queue = queue.Queue()
                sq_ms.put(stop_msg)
                sq_ms.put(None)
                for ev in vv.stream_sentences_pi_audio(sq_ms, fps=fps):
                    yield json.dumps(ev) + "\n"
                yield json.dumps({"event": "ready", "text": "ASK NEXT QUESTION"}) + "\n"
                yield json.dumps({"event": "done", "route": "MUSIC_STOP", "answer": stop_msg}) + "\n"
                return

            is_music, music_topic = detect_music_intent(transcript)
            if is_music and music_topic:
                mp.stop()
                # Overlap yt-dlp resolution with the instant TTS cue so music starts ~3x faster
                resolved_box: Dict[str, Any] = {"track": None}
                def _resolve_bg() -> None:
                    resolved_box["track"] = mp.resolve_track(music_topic)
                t_res = threading.Thread(target=_resolve_bg, daemon=True)
                t_res.start()

                sq_ack: queue.Queue = queue.Queue()
                sq_ack.put("Playing your song.")
                sq_ack.put(None)
                for ev in vv.stream_sentences_pi_audio(sq_ack, fps=fps):
                    yield json.dumps(ev) + "\n"

                t_res.join(timeout=15.0)
                track = resolved_box["track"]
                if not track:
                    ans_nf = "I could not find that song right now."
                    sq_nf: queue.Queue = queue.Queue()
                    sq_nf.put(ans_nf)
                    sq_nf.put(None)
                    for ev in vv.stream_sentences_pi_audio(sq_nf, fps=fps):
                        yield json.dumps(ev) + "\n"
                    yield json.dumps({"event": "ready", "text": "ASK NEXT QUESTION"}) + "\n"
                    yield json.dumps({"event": "done", "route": "MUSIC_NOT_FOUND", "answer": ans_nf}) + "\n"
                    return
                ans_m = f"Playing {track['title']}."
                started = mp.start_playback(track)
                yield json.dumps({"event": "music", "title": track["title"], "playing_on_pi": started}) + "\n"
                yield json.dumps({"event": "done", "route": "MUSIC_PLAY", "answer": ans_m}) + "\n"
                return

            is_vid, vid, target_url, err_msg = vv.resolve_video_query(transcript)
            if is_vid:
                mp.stop()
                _log("VIDEO", f"Query '{transcript}' -> id={vid} url={target_url} err={err_msg}")
                sq_vid: queue.Queue = queue.Queue()
                ans_vid = (
                    f"Playing video on Jelly display."
                    if (vid and target_url)
                    else (err_msg or "I could not open that video link.")
                )
                sq_vid.put(ans_vid)
                sq_vid.put(None)
                for ev in vv.stream_sentences_pi_audio(sq_vid, fps=fps):
                    yield json.dumps(ev) + "\n"
                if vid and target_url:
                    yield json.dumps({"event": "video", "frames_url": f"/v1/video/frames?id={vid}&fps=12&audio=pi"}) + "\n"
                yield json.dumps({"event": "done", "route": "VIDEO_LINK", "answer": ans_vid}) + "\n"
                return

            sentence_q: queue.Queue = queue.Queue()
            event_q: queue.Queue = queue.Queue()
            state_box: Dict[str, Any] = {
                "buf": "",
                "emitted_any": False,
                "first_checked": False,
                "abstain_deferred": False,
                "route": "UNKNOWN",
                "answer": "",
                "done": False,
            }
            _refusal_prefix_re = _re.compile(
                r"^(?:i\s+(?:cannot|can't|am\s+sorry|don't\s+have|do\s+not\s+have|don't\s+see)|"
                r"as\s+an\s+ai|i\s+lack|i\s+was\s+not\s+trained)",
                _re.IGNORECASE,
            )

            def _on_status(msg: str) -> None:
                event_q.put({"event": "status", "text": str(msg)[:22]})

            def _on_token(tok: str) -> None:
                if state_box["abstain_deferred"]:
                    return
                state_box["buf"] += tok
                chunks, rem = split_ready_tts_chunks(state_box["buf"])
                if not chunks:
                    return
                if not state_box["first_checked"]:
                    state_box["first_checked"] = True
                    if _refusal_prefix_re.match(chunks[0]):
                        state_box["abstain_deferred"] = True
                        return
                state_box["buf"] = rem
                for ch in chunks:
                    state_box["emitted_any"] = True
                    sentence_q.put(ch)

            def _run_orch() -> None:
                with app.state.orch_lock:
                    prev_cb = getattr(orch, "_stream_token_cb", None)
                    prev_status_cb = getattr(orch, "_status_cb", None)
                    # Keep live token callback disabled until the single final answer is verified
                    # (prevents double speaking: refusal/draft + NOVA corrected answer).
                    orch._stream_token_cb = None
                    orch._status_cb = _on_status
                    try:
                        _on_status("THINKING...")
                        verified = orch.process_query(transcript)
                        meta = getattr(orch, "last_meta", {}) or {}
                        state_box["route"] = str(meta.get("route") or "UNKNOWN")
                        final_ans = verified.final_text if verified else ""
                        cleaned = clean_text_for_tts(final_ans)
                        state_box["answer"] = cleaned if state_box["route"] == "COLLEGE" else final_ans

                        parts, tail = split_ready_tts_chunks(cleaned, min_sentence_chars=6, clause_flush_chars=80)
                        for p in parts:
                            sentence_q.put(p)
                        if tail.strip():
                            sentence_q.put(tail.strip())
                    except Exception as exc:
                        err_msg = "Sorry, I had trouble answering that. Please try again."
                        state_box["route"] = "ERROR"
                        state_box["answer"] = err_msg
                        sentence_q.put(err_msg)
                        _on_status("RETRYING...")
                        print(f"[VOICE_STREAM] Error: {exc}")
                    finally:
                        orch._stream_token_cb = prev_cb
                        orch._status_cb = prev_status_cb
                        sentence_q.put(None)

            def _audio_pump() -> None:
                try:
                    for ev in vv.stream_sentences_pi_audio(sentence_q, fps=fps):
                        event_q.put(ev)
                    # Always cue the user verbally once answer audio has completely finished playing
                    prompt_audio = vv.get_cached_prompt_audio(NEXT_QUESTION_PROMPT, fps=fps)
                    if prompt_audio is not None:
                        p_wav, p_lips = prompt_audio
                        started = vv.start_wav_playback_process(p_wav)
                        event_q.put({
                            "event": "speak",
                            "playing_on_pi": started is not None,
                            "fps": fps,
                            "lips": p_lips,
                            "duration_ms": int(len(p_lips) * 1000 / max(1, fps)),
                            "text": NEXT_QUESTION_PROMPT,
                            "is_prompt": True,
                        })
                        if started is not None:
                            vv._cleanup_playback(started[0], started[1])
                    event_q.put({"event": "ready", "text": "ASK NEXT QUESTION"})
                finally:
                    state_box["done"] = True
                    event_q.put(None)

            threading.Thread(target=_run_orch, daemon=True).start()
            threading.Thread(target=_audio_pump, daemon=True).start()

            while True:
                try:
                    ev = event_q.get(timeout=3.0)
                except queue.Empty:
                    # Keepalive heartbeat prevents ESP32 idle timeout during web search / Pi synthesis
                    yield json.dumps({"event": "status", "text": "WORKING..."}) + "\n"
                    continue
                if ev is None:
                    break
                yield json.dumps(ev) + "\n"
            yield json.dumps({"event": "done", "route": state_box["route"], "answer": state_box["answer"]}) + "\n"

        return StreamingResponse(ndjson_gen(), media_type="application/x-ndjson")

    @app.get("/v1/tts/{tts_id}.wav")
    def get_tts_wav(tts_id: str) -> Response:
        wav_bytes = get_voice().get_cached_tts_wav(tts_id)
        if not wav_bytes:
            raise HTTPException(status_code=404, detail="TTS clip not found or expired")
        return Response(content=wav_bytes, media_type="audio/wav")

    @app.get("/v1/tts/{tts_id}.pcm")
    def get_tts_pcm(tts_id: str) -> Response:
        wav_bytes = get_voice().get_cached_tts_wav(tts_id)
        if not wav_bytes:
            raise HTTPException(status_code=404, detail="TTS clip not found or expired")
        return Response(content=wav_to_pcm16(wav_bytes), media_type="application/octet-stream")

    @app.get("/v1/music/status")
    def music_status() -> Dict[str, Any]:
        return get_music().status()

    @app.post("/v1/music/stop")
    def music_stop() -> Dict[str, Any]:
        stopped = get_music().stop() + get_voice().stop_active_video()
        _log("STOP", f"Manual stop ({stopped} process(es) killed)")
        return {"status": "stopped", "processes_stopped": stopped}

    @app.post("/v1/media/stop_check")
    async def media_stop_check(
        request: Request,
        sample_rate: int = Query(default=16000, ge=8000, le=48000),
    ) -> Dict[str, Any]:
        """Lightweight mid-playback check: stops video/music ONLY on 'stop it' / 'Jelly stop it'."""
        vv = get_voice()
        mp = get_music()
        raw_body = await request.body()
        if not raw_body:
            return {"stop": False, "transcript": ""}
        try:
            transcript = vv.transcribe(raw_body, sample_rate=sample_rate)
        except RuntimeError:
            return {"stop": False, "transcript": ""}
        if transcript and detect_jelly_stop_it(transcript):
            stopped = mp.stop() + vv.stop_active_video()
            _log("STOP_VOICE", f"'{transcript}' -> killed {stopped} proc(s)")
            return {
                "stop": True,
                "transcript": transcript,
                "processes_stopped": stopped,
                "tts_pi_play_url": "/v1/tts/next_question/play_pi?fps=12",
                "text": "Ask your next question.",
            }
        if transcript:
            _log("STOP_CHECK", f"Ignored during media: '{transcript}'")
        return {"stop": False, "transcript": transcript}

    @app.get("/v1/tts/next_question/play_pi")
    def play_next_question_prompt(fps: int = Query(default=12, ge=4, le=20)) -> Dict[str, Any]:
        vv = get_voice()
        prompt_audio = vv.get_cached_prompt_audio(NEXT_QUESTION_PROMPT, fps=fps)
        if prompt_audio is None:
            return {"playing_on_pi": False, "fps": fps, "lips": "", "duration_ms": 0}
        wav_bytes, lips = prompt_audio
        started = vv.play_wav_on_pi_speaker(wav_bytes)
        return {
            "playing_on_pi": started,
            "fps": fps,
            "lips": lips,
            "duration_ms": int(len(lips) * 1000 / max(1, fps)),
            "text": NEXT_QUESTION_PROMPT,
        }

    @app.get("/v1/tts/{tts_id}/play_pi")
    def play_tts_on_pi(tts_id: str, fps: int = Query(default=12, ge=4, le=20)) -> Dict[str, Any]:
        vv = get_voice()
        wav_bytes = vv.get_cached_tts_wav(tts_id)
        if not wav_bytes:
            raise HTTPException(status_code=404, detail="TTS clip not found or expired")
        lips = compute_lipsync_timeline(wav_bytes, fps=fps)
        started = vv.play_wav_on_pi_speaker(wav_bytes)
        return {
            "playing_on_pi": started,
            "fps": fps,
            "lips": lips,
            "duration_ms": int(len(lips) * 1000 / fps),
        }

    @app.get("/v1/video/frames")
    def stream_video_frames(
        id: Optional[str] = Query(default=None),
        url: Optional[str] = Query(default=None),
        w: int = Query(default=160, ge=64, le=320),
        h: int = Query(default=128, ge=64, le=240),
        fps: int = Query(default=12, ge=2, le=24),
        max_seconds: int = Query(default=0, ge=0, le=3600),
        start: int = Query(default=0, ge=0, le=36000),
        audio: str = Query(default="none"),
        demo: bool = Query(default=False),
    ):
        vv = get_voice()
        if demo:
            return StreamingResponse(
                vv.stream_esp32_frames("", width=w, height=h, fps=fps, max_seconds=max_seconds, demo=True),
                media_type="application/octet-stream",
            )
        target_url = None
        pre_video_url = None
        pre_audio_url = None
        http_headers = None
        if id:
            entry = vv.get_video(id)
            if entry:
                target_url = entry.get("url")
                pre_video_url = entry.get("video_url")
                pre_audio_url = entry.get("audio_url")
                http_headers = entry.get("headers")
        elif url and is_safe_media_url(url):
            target_url = url
        if not target_url:
            _log("VIDEO_ERR", f"Missing video URL or expired id={id}")
            raise HTTPException(status_code=404, detail="Video URL or id not found")
        _log("VIDEO", f"Streaming id={id} fps={fps} start={start} audio={audio}")
        return StreamingResponse(
            vv.stream_esp32_frames(
                target_url,
                width=w,
                height=h,
                fps=fps,
                max_seconds=max_seconds,
                play_pi_audio=(audio.lower() == "pi"),
                pre_video_url=pre_video_url,
                pre_audio_url=pre_audio_url,
                http_headers=http_headers,
                start_seconds=start,
            ),
            media_type="application/octet-stream",
        )

    @app.get("/v1/video/audio")
    def stream_video_audio(
        id: Optional[str] = Query(default=None),
        url: Optional[str] = Query(default=None),
        sample_rate: int = Query(default=16000, ge=8000, le=24000),
        max_seconds: int = Query(default=45, ge=3, le=120),
    ):
        vv = get_voice()
        target_url = None
        if id:
            entry = vv.get_video(id)
            if entry:
                target_url = entry.get("audio_url") or entry.get("url")
        elif url and is_safe_media_url(url):
            target_url = url
        if not target_url:
            _log("VIDEO_ERR", f"Missing video URL or expired id={id}")
            raise HTTPException(status_code=404, detail="Video URL or id not found")
        _log("VIDEO", f"Streaming id={id} fps={fps} start={start} audio={audio}")
        return StreamingResponse(
            vv.stream_esp32_video_audio(target_url, sample_rate=sample_rate, max_seconds=max_seconds),
            media_type="application/octet-stream",
        )

    @app.post("/v1/chat/stream")
    def chat_stream(req: ChatRequest):
        orch = get_orch()

        def event_gen():
            t0 = time.time()
            verified = orch.process_query(req.message)
            meta = getattr(orch, "last_meta", {}) or {}
            answer = verified.final_text if verified else ""
            stream_filter = SentenceStreamFilter(orch.output_filter)
            words = answer.split(" ")
            tokens = [w + (" " if i < len(words) - 1 else "") for i, w in enumerate(words)]
            for sentence in stream_filter.filter_stream(tokens):
                yield f"event: token\ndata: {json.dumps({'text': sentence})}\n\n"
            done_payload = {
                "route": str(meta.get("route") or "UNKNOWN"),
                "sources": meta.get("sources") or [],
                "blocked": bool(meta.get("blocked", False)),
                "latency_ms": meta.get("latency_ms") or int((time.time() - t0) * 1000),
                "model_version": settings.MODEL_VERSION,
                "data_version": settings.DATA_VERSION,
            }
            yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.post("/v1/session/reset")
    def reset_session(req: ResetRequest) -> Dict[str, str]:
        orch = get_orch()
        if hasattr(orch.context_manager, "reset"):
            orch.context_manager.reset()
        elif hasattr(orch.context_manager, "clear"):
            orch.context_manager.clear()
        else:
            from intelligence.context_manager import ConversationContextManager
            orch.context_manager = ConversationContextManager()
        return {"status": "reset", "session_id": req.session_id}

    return app


app = create_app()

