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

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings
from main import NovaOrchestrator
from safety import SentenceStreamFilter


class ChatRequest(BaseModel):
    session_id: str = Field(default="default")
    message: str


class ChatResponse(BaseModel):
    answer: str
    route: str
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    blocked: bool = False
    latency_ms: int = 0
    truth_state: str = "VERIFIED"
    model_version: str = settings.MODEL_VERSION
    data_version: str = settings.DATA_VERSION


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


def create_app(orchestrator: Optional[NovaOrchestrator] = None) -> FastAPI:
    app = FastAPI(title="Jelly - PIET Robot NOVA API", version="1.0.0")
    app.state.orchestrator = orchestrator

    def get_orch() -> NovaOrchestrator:
        if app.state.orchestrator is None:
            app.state.orchestrator = NovaOrchestrator()
        return app.state.orchestrator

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
        orch = get_orch()
        t0 = time.time()
        verified = orch.process_query(req.message)
        meta = getattr(orch, "last_meta", {}) or {}
        latency_ms = meta.get("latency_ms") or int((time.time() - t0) * 1000)
        return ChatResponse(
            answer=verified.final_text if verified else "",
            route=str(meta.get("route") or "UNKNOWN"),
            sources=meta.get("sources") or [],
            blocked=bool(meta.get("blocked", False)),
            latency_ms=latency_ms,
            truth_state=verified.response_state.value if verified else "ABSTAIN",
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

