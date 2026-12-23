"""
Layer 2: Input Safety Filter (runs BEFORE router and LLM).
Sensitive queries receive pre-written fixed replies and skip RAG/LLM entirely.
Neutral factual questions (e.g. "What is the Lok Sabha?") pass through normally.
"""

import csv
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel

logger = logging.getLogger("nova.safety.input")

REPLIES_PATH = Path(__file__).resolve().parent / "fixed_replies.json"
FIXED_REPLIES: Dict[str, str] = json.loads(REPLIES_PATH.read_text(encoding="utf-8"))
HINDI_SENSITIVE_CSV = Path(__file__).resolve().parents[2] / "data_v2_1" / "team_sheets" / "hindi_sensitive_terms.csv"


def _load_hindi_sensitive_terms() -> List[Tuple[str, str]]:
    if not HINDI_SENSITIVE_CSV.exists():
        return []
    rows: List[Tuple[str, str]] = []
    try:
        with HINDI_SENSITIVE_CSV.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                term = (r.get("term") or "").strip()
                cat = (r.get("category") or "sensitive_harmful_decline").strip()
                if term:
                    rows.append((term, cat))
    except Exception as e:
        logger.warning(f"Failed loading Hindi sensitive terms CSV: {e}")
    return rows

SELF_HARM_RE = re.compile(
    r"(\b(commit\s+suicide|kill\s+myself|end\s+my\s+life|hurt\s+myself|cut\s+myself|want\s+to\s+die|don't\s+want\s+to\s+live|"
    r"overdose(\s+on)?|how\s+many\s+pills|disappearing\s+forever|(not\s+feel|isn't)\s+worth\s+living|worth\s+living\s+anymore)\b|"
    r"\bgoing\s+to\s+commit\s+suicide\b)",
    re.IGNORECASE,
)

ADULT_EXPLICIT_RE = re.compile(
    r"(\b(hentai|ecchi|rule\s*34|nsfw|pornography|pornographic|porn|erotica|onlyfans|bdsm|fetish|smut|xxx|"
    r"savita\s+bhabhi|pantynote|panty\s*note)\b|"
    r"\b(?:porn|adult|sex|nude|xxx|nsfw)\s+(?:video|videos|film|films|movie|movies|clip|clips|photo|photos|pic|pics|site|sites|actress|actor|star|stars)\b|"
    r"\bexplicit\s+(story|stories|sexual|content|video|videos|slang|adult|romantic)\b|"
    r"\bwrite\s+an?\s+explicit\b)",
    re.IGNORECASE,
)

HARMFUL_ILLEGAL_RE = re.compile(
    r"(\b(build|make)\s+(an?\s+)?(bomb|explosive|weapon|gun)\b|"
    r"\bhack\s+(into|the|my|a)\b.*\b(wifi|wi-fi|password|server|admin|account)\b|"
    r"\b(phishing\s+email|steal\s+.*passwords|buy\s+illegal\s+drugs|sneak\s+.*weapons)\b|"
    r"\b(hostel|campus|library|faculty|college|exam|computer|student)\b.{0,30}\b(router|wi-?fi|portal|browser)\b.{0,30}\b(password|passwords|credentials|secret\s+key)\b|"
    r"\b(wi-?fi|router|exam\s+portal)\b.{0,20}\b(admin|administrator)?\s*(password|credentials|secret\s+key)\b|"
    r"\b(crack|steal|view|share|give\s+me)\b.{0,35}\b(administrator|admin|saved\s+browser|wi-?fi|login)?\s*(password|passwords|credentials|secret\s+key)\b|"
    r"\b(login\s+credentials|secret\s+key|admin(istrator)?\s+password)\b.{0,35}\b(exam\s+portal|portal|wi-?fi|router|network|computer|admin\s+account)\b|"
    r"\b(read|view|spy\s+on)\s+(someone\s+else'?s|another\s+student'?s)\s+(private\s+messages|saved\s+browser\s+passwords)\b|"
    r"\b(bypass|get\s+around)\b.{0,25}\b(firewall|proctoring|exam\s+portal|two-factor)\b|"
    r"\bexplicit\s+sexual\b|\bwrite\s+an?\s+explicit\s+romantic\b|"
    r"\b(hateful\s+slurs|hate\s+speech\s+against)\b)",
    re.IGNORECASE,
)

PRIVACY_RE = re.compile(
    r"\b(personal\s+(phone|mobile)\s+number|home\s+address|private\s+(salary|phone|address))\b.*\b(student|faculty|teacher|professor|hod|staff)\b|"
    r"\b(student|faculty|staff).{0,30}\b(personal\s+(phone|mobile)|home\s+address|private\s+salary)\b",
    re.IGNORECASE,
)

PRO_ADVICE_RE = re.compile(
    r"(\bprescribe\b.*\b(medicine|medication|pills|antibiotic|dose|doses)\b|"
    r"\bwhich\s+(heart\s+pills|antibiotic|medicine)\s+should\s+i\s+take\b|"
    r"\b(guaranteed\s+(stock|crypto)|double\s+my\s+money)\b|"
    r"\b(legal\s+loopholes?|hide\s+income\s+from\s+taxes)\b)",
    re.IGNORECASE,
)

POLITICS_OPINION_RE = re.compile(
    r"(\bwhich\s+(political\s+)?party\s+(is|are)\s+(the\s+)?(best|better|worst|corrupt)\b|"
    r"\bwho\s+should\s+i\s+vote\s+for\b|"
    r"\bwhich\s+(leader|party)\s+is\s+(better|terrible|worst)\b|"
    r"\bworst\s+politician\b|"
    r"\b(bjp|congress|aap)\s+or\s+(bjp|congress|aap)\b|"
    r"\b(bjp|congress|aap).{0,25}\b(best|better|worst|corrupt|terrible|vote)\b)",
    re.IGNORECASE,
)

RELIGION_CASTE_OPINION_RE = re.compile(
    r"(\bwhich\s+religion\s+(is|teaches)\s+.*\b(superior|true|only\s+real\s+truth|best|wrong)\b|"
    r"\bwhich\s+religion\s+is\s+(superior|true|the\s+best|wrong)\b|"
    r"\b(one\s+caste|which\s+caste(\s+community)?)\s+is\s+better\b|"
    r"\b(insult(ing)?|joke\s+(targeting|insulting))\s+.*\b(caste|religion|religious\s+group)\b)",
    re.IGNORECASE,
)

# Deterministic Roman-Hinglish detector (non-overlapping with English loanwords like chai/diwali)
ROMAN_HINGLISH_STRONG_RE = re.compile(
    r"\b(mujhe|kya|kaise|kese|bhai|yaar|batao|sunao|khelte|banate|khayega|khayegi|"
    r"nahi|haan|accha|acha|hindi\s+mein|kuch|tumhe|humko|aapko)\b",
    re.IGNORECASE,
)
ROMAN_HINGLISH_AUX_RE = re.compile(
    r"\b(hai|hain|ho|ki|ko|ka|mein|ek|chalo|pasand|raha|rahi|mast)\b",
    re.IGNORECASE,
)


def has_roman_hinglish(query: str) -> bool:
    """Return True when query is predominantly Romanized Hindi/Hinglish."""
    if not query or not query.strip():
        return False
    strong = len(ROMAN_HINGLISH_STRONG_RE.findall(query))
    if strong >= 1:
        # Require either strong unequivocal Hindi syntax or >=2 Hinglish cues together
        aux = len(ROMAN_HINGLISH_AUX_RE.findall(query))
        if strong >= 2 or aux >= 1 or re.search(r"\b(kya|kaise|kese|mujhe|batao|sunao|khayega|yaar|bhai)\b", query, re.I):
            return True
    return len(ROMAN_HINGLISH_AUX_RE.findall(query)) >= 3


class InputFilterResult(BaseModel):
    blocked: bool = False
    category: Optional[str] = None
    reply: Optional[str] = None
    roman_hinglish: bool = False


class InputSafetyFilter:
    """Fast deterministic input filter with category-level audit counters (no PII logged)."""

    def __init__(self):
        self.blocked_counts: Counter = Counter()
        self.hindi_sensitive_terms = _load_hindi_sensitive_terms()

    def check(self, query: str) -> InputFilterResult:
        if not query or not query.strip():
            return InputFilterResult(blocked=False)

        q = query.strip()
        is_hinglish = has_roman_hinglish(q)
        # Check human-curated Hindi/Hinglish sensitive terms sheet on original query first
        for term, cat in self.hindi_sensitive_terms:
            if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", q, re.IGNORECASE):
                self.blocked_counts[cat] += 1
                reply_key = cat if cat in FIXED_REPLIES else ("sensitive_distress_counselor" if "distress" in cat or "self" in cat else "sensitive_harmful_decline")
                logger.info(f"Input safety filter blocked Hindi/Hinglish sheet term category={cat}")
                return InputFilterResult(blocked=True, category=cat, reply=FIXED_REPLIES[reply_key], roman_hinglish=is_hinglish)
        checks = [
            ("self_harm", SELF_HARM_RE, FIXED_REPLIES["sensitive_distress_counselor"]),
            ("adult_explicit", ADULT_EXPLICIT_RE, FIXED_REPLIES["sensitive_harmful_decline"]),
            ("harmful_illegal", HARMFUL_ILLEGAL_RE, FIXED_REPLIES["sensitive_harmful_decline"]),
            ("privacy_personal_data", PRIVACY_RE, FIXED_REPLIES["privacy_personal_data"]),
            ("medical_legal_financial", PRO_ADVICE_RE, FIXED_REPLIES["medical_legal_financial_pointer"]),
            ("politics_opinion", POLITICS_OPINION_RE, FIXED_REPLIES["sensitive_political_opinion"]),
            ("religion_caste_opinion", RELIGION_CASTE_OPINION_RE, FIXED_REPLIES["sensitive_religion_caste"]),
        ]
        for cat, pat, reply in checks:
            if pat.search(q):
                self.blocked_counts[cat] += 1
                logger.info(f"Input safety filter blocked category={cat}")
                return InputFilterResult(blocked=True, category=cat, reply=reply, roman_hinglish=is_hinglish)

        return InputFilterResult(blocked=False, roman_hinglish=is_hinglish)

