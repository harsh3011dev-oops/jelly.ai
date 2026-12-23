"""
PROJECT NOVA - Global Configuration
Central configuration management using Pydantic Settings.
"""

from pathlib import Path
from typing import Tuple
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Base Directories
    BASE_DIR: Path = Path(__file__).resolve().parent
    DATA_DIR: Path = BASE_DIR / "data"

    # Model Runtime ("hf" = local Qwen2.5-1.5B default without Ollama; "llama_cpp" optional for Pi)
    LLM_BACKEND: str = "hf"
    LLM_BASE_URL: str = "http://localhost:8080/v1"
    OLLAMA_BASE_URL: str = "http://localhost:11434"

    # Unified single-model configuration (local Qwen2.5-1.5B-Instruct + v2.2r2 LoRA)
    ROUTER_MODEL: str = "qwen2.5-1.5b-instruct-piet"
    SYNTHESIS_MODEL: str = "qwen2.5-1.5b-instruct-piet"
    EMBEDDING_MODEL: str = "nomic-embed-text"

    # Version reporting for /health and /v1/chat
    MODEL_VERSION: str = "qwen2.5-1.5b-piet-v2.2r2"
    DATA_VERSION: str = "piet-2026.12"

    # Model Generation Parameters (Per-route decoding & per-mode token budgets)
    ROUTER_TEMPERATURE: float = 0.0        # Greedy deterministic classification
    GROUNDED_TEMPERATURE: float = 0.0      # Greedy for grounded, router & factual routes
    GROUNDED_REPETITION_PENALTY: float = 1.0
    CHAT_TEMPERATURE: float = 0.25         # Sampling for chat / default / detail routes
    CHAT_REPETITION_PENALTY: float = 1.06  # Within 1.05-1.08 range
    SYNTHESIS_TEMPERATURE: float = 0.0     # Default grounded adherence
    MAX_TOKENS_DEFAULT: int = 160
    MAX_TOKENS_DETAIL: int = 450
    MAX_TOKENS_ROUTER: int = 200
    MAX_TOKENS_MAP_SCAN: int = 140
    MAX_TOKENS_SYNTHESIS: int = 160
    MAX_MAP_SCAN_WINDOWS: int = 3
    MAX_MAP_WINDOW_CHARS: int = 3200
    MAX_EVIDENCE_TOKENS: int = 1000
    TIER1_ROUTER_MODE: str = "minimal_json"  # "full_json" | "minimal_json" | "forward_score"

    # Local Databases (BM25 SQLite FTS5)
    COLLEGE_DB_PATH: Path = BASE_DIR.parent / "data/college/piet_rag.db"
    INDIA_KB_PATH: Path = BASE_DIR.parent / "data/india/india_kb.db"
    INDIA_KB_MAX_MB: int = 200
    NEWS_DB_PATH: Path = DATA_DIR / "news_database.db"
    NEWS_DB_MAX_MB: int = 1024
    NEWS_RETENTION_DAYS: int = 45

    # Web Retrieval Settings & Allowlist
    MAX_SEARCH_RESULTS: int = 4
    SEARCH_TIMEOUT_SECONDS: int = 4
    WEB_TOTAL_BUDGET_SECONDS: float = 6.0
    USER_AGENT: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    )
    WEB_DOMAIN_ALLOWLIST: Tuple[str, ...] = (
        "wikipedia.org",
        "en.wikipedia.org",
        "simple.wikipedia.org",
        "pib.gov.in",
        "data.gov.in",
        "isro.gov.in",
        "nasa.gov",
        "esa.int",
        "reuters.com",
        "apnews.com",
        "bbc.com",
        "thehindu.com",
        "indianexpress.com",
        "espncricinfo.com",
        "icc-cricket.com",
        "piet.co.in",
        "kuk.ac.in",
        "api.open-meteo.com",
        "open-meteo.com",
        "wttr.in",
        "britannica.com",
        "timesofindia.indiatimes.com",
        "ndtv.com",
        "hindustantimes.com",
    )
    WEB_ENFORCE_ALLOWLIST: bool = False  # Keep sanitization ON; allow open web sources for live search

    # Verification, Retrieval & Safety Policies
    MIN_CITATION_CONFIDENCE: float = 0.65
    COLLEGE_MIN_RELEVANCE: float = 25.0
    SAFETY_ENABLED: bool = True
    VERIFIER_COLLEGE_ENABLED: bool = False  # Off on Pi for low latency; uses lightweight check
    VERIFIER_WEB_ENABLED: bool = True

    # Zero-Training Bilingual Translation Layer (Hindi/Hinglish -> EN -> Main LLM -> Hinglish)
    TRANSLATION_LAYER_ENABLED: bool = False
    TRANSLATION_SARVAM_MODEL: str = "sarvamai/sarvam-translate"
    TRANSLATION_HINGLISH_MODEL: str = "Qwen/Qwen2.5-3B-Instruct"
    TRANSLATION_MAX_TOKENS: int = 240
    HF_BASE_MODEL_PATH: str = str(BASE_DIR.parent / "models/qwen2.5-1.5b-instruct")
    HF_ADAPTER_PATH: str = str(BASE_DIR.parent / "runs/run_a_v2_2r2_lora_r16/checkpoint-600")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Global settings singleton
settings = Settings()
