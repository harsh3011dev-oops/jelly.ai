"""
Length-mode detector for PIET Campus Robot / Project NOVA.
Switches between GENERAL (default 1-3 sentences) and GENERAL_DETAIL (6-12 sentences)
using deterministic regex rules loaded from contracts/detail_triggers.json.
"""

import json
import re
from pathlib import Path
from typing import Dict, Optional

CONTRACTS_DIR = Path(__file__).resolve().parents[2] / "contracts"
DEFAULT_TRIGGERS_PATH = CONTRACTS_DIR / "detail_triggers.json"
DEFAULT_PROMPTS_PATH = CONTRACTS_DIR / "prompts_v2.json"

WORD_COUNT_RE = re.compile(
    r"\b(?:in|about|around|roughly|approximately|at\s+least)\s+(\d+)\s+words?\b",
    re.IGNORECASE,
)
SENTENCE_COUNT_RE = re.compile(
    r"\b(?:in|at\s+least|exactly)\s+(\d+)\s+sentences?\b",
    re.IGNORECASE,
)
HINDI_HINGLISH_DETAIL_RE = re.compile(
    r"(\b(?:detail\s+mein|details\s+mein|vistar\s+se|vistaar\s+se|poori\s+jankari|puri\s+jankari|"
    r"step\s+by\s+step|lamba\s+jawab|bada\s+jawab)\b|"
    r"विस्तार\s+से|पूरी\s+जानकारी|डिटेल\s+में|स्टेप\s+बाय\s+स्टेप|पूरा\s+समझाओ|विस्तृत)",
    re.IGNORECASE,
)


class LengthModeSelector:
    """Deterministic classifier selecting GENERAL vs GENERAL_DETAIL prompt variants."""

    def __init__(self, triggers_path: Optional[Path] = None, prompts_path: Optional[Path] = None):
        tpath = Path(triggers_path) if triggers_path else DEFAULT_TRIGGERS_PATH
        ppath = Path(prompts_path) if prompts_path else DEFAULT_PROMPTS_PATH
        cfg = json.loads(tpath.read_text(encoding="utf-8"))
        self.min_words = int(cfg.get("min_word_threshold", 80))
        self.min_sentences = int(cfg.get("min_sentence_threshold", 5))
        self.neg_patterns = [re.compile(p, re.IGNORECASE) for p in cfg.get("negative_patterns", [])]
        self.pos_patterns = [re.compile(p, re.IGNORECASE) for p in cfg.get("positive_patterns", [])]
        self.prompts: Dict[str, str] = json.loads(ppath.read_text(encoding="utf-8")).get("system_prompts", {})

    def is_detail_request(self, query: str) -> bool:
        if not query or not query.strip():
            return False
        text = query.strip()

        # Explicit short numeric bounds always win over positive verbs like "explain"
        m_words = WORD_COUNT_RE.search(text)
        if m_words:
            n_words = int(m_words.group(1))
            if n_words < self.min_words:
                return False

        m_sents = SENTENCE_COUNT_RE.search(text)
        if m_sents:
            n_sents = int(m_sents.group(1))
            if n_sents < self.min_sentences:
                return False

        for neg in self.neg_patterns:
            if neg.search(text):
                return False

        if HINDI_HINGLISH_DETAIL_RE.search(text):
            return True

        for pos in self.pos_patterns:
            if pos.search(text):
                return True

        return False

    def detect_mode(self, query: str, is_piet_route: bool = False) -> str:
        if is_piet_route:
            return "PIET"
        return "GENERAL_DETAIL" if self.is_detail_request(query) else "GENERAL"

    def select_system_prompt(self, query: str, is_piet_route: bool = False) -> str:
        variant = self.detect_mode(query, is_piet_route=is_piet_route)
        return self.prompts[variant]


_DEFAULT_SELECTOR: Optional[LengthModeSelector] = None


def detect_length_mode(query: str, is_piet_route: bool = False) -> str:
    global _DEFAULT_SELECTOR
    if _DEFAULT_SELECTOR is None:
        _DEFAULT_SELECTOR = LengthModeSelector()
    return _DEFAULT_SELECTOR.detect_mode(query, is_piet_route=is_piet_route)
