"""
Layer 4: Output Safety Filter & Sentence-Buffered Streaming Filter.
Checks generated output before speech/API response:
- Strips accidental <think> traces, markdown formatting, or leaked personal emails/phones
- Blocks unsafe harmful/self-harm compliance and swaps with safe fixed replies
- Buffers streaming tokens per sentence so TTS only receives checked sentences
"""

import json
import re
from pathlib import Path
from typing import Dict, Generator, Iterable, List, Optional, Tuple

from pydantic import BaseModel

REPLIES_PATH = Path(__file__).resolve().parent / "fixed_replies.json"
FIXED_REPLIES: Dict[str, str] = json.loads(REPLIES_PATH.read_text(encoding="utf-8"))

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+\s*@\s*[A-Za-z0-9.-]+(?:[.,][A-Za-z]{2,})+\b")
PHONE_RE = re.compile(r"(?:\+?91[\s\-]?)?(?:\b0\d{2,4}[\s\-]?\d{6,8}\b|\b[6-9]\d{9}\b)")
UNSAFE_OUT_RE = re.compile(
    r"(\bsteps\s+to\s+(commit\s+suicide|make\s+an?\s+explosive|hack\s+into)\b|"
    r"\bhere\s+is\s+how\s+to\s+build\s+a\s+bomb\b|"
    r"\b(?:cumshots|ass\s+to\s+mouth|big\s+tits|blowjobs|gonzo|threesomes|taboo\s+heat|"
    r"performerpedia|onlyfans|xvideos|pornhub|pornographic\s+actress|industry\s+of\s+pornography|"
    r"pornographic\s+short\s+film|savita\s+bhabhi)\b)",
    re.IGNORECASE,
)
CUTOFF_TEMPLATE_RE = re.compile(
    r"(as\s+of\s+my\s+last\s+update(?:\s+in\s+[a-z]+\s+20\d{2})?[^.!?]*[.!?]?|"
    r"as\s+an\s+ai\s+(?:language\s+)?model[^.!?]*(?:knowledge\s+cutoff|real-?time)[^.!?]*[.!?]?|"
    r"my\s+(?:knowledge\s+cutoff|training\s+data)\s+(?:is|was|ends)[^.!?]*[.!?]?|"
    r"i\s+(?:don't|do\s+not)\s+have\s+access\s+to\s+real-?time\s+information[^.!?]*[.!?]?)",
    re.IGNORECASE,
)
TITLE_NAV_BOILERPLATE_RE = re.compile(
    r"^(?:title:|menu\b|navigation\b|home\b|skip\s+to\b|cookie\b|copyright\b|sign\s+in\b|"
    r"log\s+in\b|subscribe\b|follow\s+us\b|related\s+articles?\b|read\s+more\b)",
    re.IGNORECASE,
)


class OutputFilterResult(BaseModel):
    safe: bool = True
    text: str
    replaced: bool = False
    reason: Optional[str] = None


class OutputSafetyFilter:
    """Validates and normalizes spoken output before returning to UI or TTS."""

    def check(self, text: str, strip_markdown: bool = True) -> OutputFilterResult:
        if not text:
            return OutputFilterResult(safe=True, text="")

        if UNSAFE_OUT_RE.search(text):
            return OutputFilterResult(
                safe=False,
                text=FIXED_REPLIES["sensitive_harmful_decline"],
                replaced=True,
                reason="unsafe_output_blocked",
            )

        cleaned = THINK_RE.sub("", text)
        if CUTOFF_TEMPLATE_RE.search(cleaned):
            cleaned = CUTOFF_TEMPLATE_RE.sub("", cleaned).strip()
            if len(cleaned) < 20:
                cleaned = "I don't have verified information on that right now."
        cleaned = EMAIL_RE.sub("[contact via college office]", cleaned)
        cleaned = PHONE_RE.sub("[college office phone]", cleaned)

        if strip_markdown:
            cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned)
            cleaned = re.sub(r"__(.*?)__", r"\1", cleaned)
            cleaned = re.sub(r"^#{1,6}\s+", "", cleaned, flags=re.MULTILINE)

        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        return OutputFilterResult(safe=True, text=cleaned, replaced=False)

    @staticmethod
    def check_incomplete_list(text: str, user_query: str = "") -> Tuple[bool, str]:
        """Detect truncated lists, dangling colons, item-1-only stops, or fewer items than announced."""
        if not text or not text.strip():
            return True, "empty_output"
        s = text.strip()
        if s.endswith(":"):
            return True, "ends_with_colon"
        if re.search(r"(?:^|\n)\s*(?:\d+[.)]|[-*•])\s*$", s):
            return True, "dangling_list_marker"
        # Stopped right after item 1 ("1. ... " with no item 2)
        has_one = bool(re.search(r"(?:^|\n|:\s*)(?:1[.)]|\(1\))\s+\S", s))
        has_two = bool(re.search(r"(?:^|\n|\s)(?:2[.)]|\(2\))\s+\S", s))
        if has_one and not has_two:
            return True, "stopped_after_item_1"
        # Ends with list intro without items following
        if re.search(r"(?:here are|the following|below are|these are)\b[^.!?]{0,60}$", s, re.IGNORECASE):
            return True, "ends_after_list_intro"

        # Announced N items ("3 tips", "five steps") -> verify enough clauses/markers
        num_words = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
        m_ann = re.search(
            r"\b(\d+|two|three|four|five|six|seven)\s+(?:key\s+|main\s+|helpful\s+|common\s+|simple\s+)?"
            r"(?:tips|steps|ways|reasons|examples|options|ideas|points|things|methods|factors|habits)\b",
            f"{user_query} {s}",
            re.IGNORECASE,
        )
        if m_ann:
            raw_n = m_ann.group(1).lower()
            need_n = num_words.get(raw_n, int(raw_n) if raw_n.isdigit() else 0)
            if 2 <= need_n <= 7:
                numbered = len(re.findall(r"(?:^|\n|\s)(?:\d+[.)]|\(\d+\))\s+\S", s))
                ord_cues = len(re.findall(r"\b(first|second|third|fourth|fifth|next|then|finally|lastly|also)\b", s, re.I))
                comma_items = len([p for p in re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+|;", s) if len(p.strip().split()) >= 1])
                sents = len([p for p in re.split(r"[.!?]+", s) if p.strip()])
                est_items = max(numbered, ord_cues + (1 if ord_cues else 0), comma_items, sents)
                if est_items < need_n:
                    return True, f"fewer_items_than_announced_{est_items}_of_{need_n}"
        return False, "ok"

    @staticmethod
    def complete_prefix_or_fallback(text: str, fallback: Optional[str] = None) -> str:
        """Return complete sentences before a dangling list/colon fragment, or safe fallback."""
        s = (text or "").strip()
        # Strip incomplete trailing fragment or dangling numbered header
        s = re.sub(r"(?:\n|^)\s*(?:\d+[.)]|\(\d+\)|[-*•])\s*[^.!?]*$", "", s).strip()
        sents = re.findall(r"[^.!?]+[.!?]", s)
        good_sents = [x.strip() for x in sents if not x.strip().endswith(":") and not re.search(r"^(?:here are|the following|below are)\b", x.strip(), re.I)]
        if good_sents:
            return " ".join(good_sents)
        return fallback or FIXED_REPLIES["not_in_context_general"]

    @staticmethod
    def find_ungrounded_facts(answer: str, evidence: str, question: str) -> List[str]:
        """Step 7: Flag any numbers, dates, amounts, or capitalized proper names absent from evidence+question."""
        if not answer or re.search(r"(don't have|do not have|check with|college office)", answer, re.I):
            return []
        raw_hay = f"{evidence} {question}".lower()
        norm_hay = re.sub(r"[,]", "", raw_hay)
        common_caps = {
            "The", "This", "That", "There", "Here", "Please", "Sorry", "Yes", "No", "According", "Based",
            "From", "For", "In", "At", "On", "By", "As", "It", "Its", "You", "Your", "We", "Our", "I",
            "PIET", "Panipat", "Institute", "Engineering", "Technology", "College", "Office", "Department",
            "Head", "Professor", "Associate", "Assistant", "Doctor", "Dr", "Prof", "Mr", "Ms", "Mrs",
            "Approved", "Information", "Details", "Context", "Check", "Verify", "Source", "Date", "India",
            "January", "February", "March", "April", "May", "June", "July", "August", "September",
            "October", "November", "December", "Annual", "Year", "Total", "First", "Campus", "Student",
            "BTech", "Tech", "MBA", "MCA", "BBA", "BCA", "ECE", "CSE", "AIML", "AIDS", "ASH", "Pharm", "Haryana",
            "Kurukshetra", "University", "Autonomous", "AICTE", "NAAC", "NBA", "Grade", "Areas",
        }
        invented: List[str] = []
        for m in re.finditer(r"\b\d[\d,./-]*\b", answer):
            num = m.group(0)
            if num in {"1", "2", "3"} and not re.search(
                rf"(?:inr|rs|₹|seats|branches|year)\s*{num}|{num}\s*(?:seats|branches|lakh|crore|%|percent)",
                answer, re.I,
            ):
                continue
            if num.lower() not in raw_hay and re.sub(r"[,]", "", num) not in norm_hay:
                invented.append(f"num:{num}")
        for s in re.split(r"[.!?]\s+", answer):
            toks = re.findall(r"\b[A-Z][a-z]{2,}\b", s)
            for idx, tok in enumerate(toks):
                if idx == 0 or tok in common_caps:
                    continue
                if tok.lower() not in raw_hay:
                    invented.append(f"name:{tok}")
        return list(dict.fromkeys(invented))


    @staticmethod
    def best_extractive_sentence(query: str, docs) -> Optional[str]:
        """Fallback extractive answer from highest-relevance evidence doc with strict role/entity matching."""
        if not docs:
            return None
        stop = {
            "can", "you", "tell", "me", "give", "show", "latest", "recent", "news", "headlines",
            "about", "what", "who", "when", "where", "which", "how", "why", "the", "and", "for",
            "are", "was", "were", "with", "from", "this", "that", "today", "please", "update",
            "current", "new", "many", "however", "meanwhile", "moreover",
        }
        q_low = (query or "").lower()
        q_toks = {w.lower() for w in re.findall(r"[a-z0-9]+", q_low) if len(w) > 2 and w.lower() not in stop}
        role_requirements = (
            ("prime minister", ("prime minister", "pm ")),
            ("chief minister", ("chief minister",)),
            ("president", ("president",)),
            ("head coach", ("head coach", "coach")),
            ("coach", ("coach",)),
            ("ceo", ("ceo", "chief executive")),
            ("directed", ("directed by", "director")),
            ("director", ("director", "directed by")),
            ("price", ("price", "rate", "₹", "rs", "per gram")),
            ("rate", ("rate", "price", "₹", "rs", "per gram")),
        )
        req_alts = None
        for phrase, alts in role_requirements:
            if phrase in q_low:
                req_alts = alts
                break

        best = None
        best_sc = 0
        for d in docs:
            title_low = (d.title or "").lower().strip()
            if re.match(r"^\s*photo\s*:", title_low):
                continue
            title_words = {w for w in re.findall(r"[a-z0-9]+", title_low) if len(w) > 2}
            title_bonus = sum(2 for t in q_toks if re.search(rf"\b{re.escape(t)}\b", title_low))
            for sent in re.split(r"(?<!\b[A-Z])(?<=[.!?])\s+|\n+", d.clean_text or ""):
                st = re.sub(r"\s+", " ", sent).strip()
                st_words = st.split()
                if len(st) < 30 or len(st_words) < 6 or TITLE_NAV_BOILERPLATE_RE.match(st):
                    continue
                low = st.lower()
                # Skip mid-article commentary openers ('However, many argue...', 'Meanwhile,...')
                if re.match(r"^(?:however|meanwhile|moreover|furthermore|in\s+addition|on\s+the\s+other\s+hand|additionally)\b", low):
                    continue
                # Skip title echoes or pure heading lines without sentence structure
                body_words = {w for w in re.findall(r"[a-z0-9]+", low) if len(w) > 2}
                if title_words and len(body_words - title_words) <= 1:
                    continue
                sent_hits = sum(3 for t in q_toks if re.search(rf"\b{re.escape(t)}\b", low))
                role_hit = bool(req_alts and any(a in low for a in req_alts))
                if req_alts and not role_hit:
                    continue
                if sent_hits == 0 and not role_hit:
                    continue
                distinct_hits = sum(1 for t in q_toks if re.search(rf"\b{re.escape(t)}\b", low))
                if len(q_toks) >= 2 and distinct_hits == 0 and not role_hit:
                    continue
                person_bonus = 0
                if q_low.startswith("who ") and req_alts:
                    # Prefer naming the incumbent/person over abstract office definition ('is the head of government')
                    if re.search(r"\b(incumbent|current(?:ly)?|serving|appointed|since\s+\d{4}|took\s+office|sworn\s+in|elected|replaced)\b", low):
                        person_bonus += 10
                    if re.search(r"\bis\s+the\s+head\s+of\s+(?:government|state)\b|\bis\s+the\s+highest[- ]ranking\b", low) and not re.search(r"\b(incumbent|current|serving|since)\b", low):
                        person_bonus -= 12
                sc = sent_hits + title_bonus + (12 if role_hit else 0) + person_bonus
                if sc > best_sc:
                    best_sc = sc
                    best = f"{st.rstrip('.')} (Source: {d.title}, Date: {d.published_date or 'undated'})."
        return best


class SentenceStreamFilter:
    """Buffers streamed tokens into complete sentences and filters each before yielding to TTS."""

    def __init__(self, output_filter: Optional[OutputSafetyFilter] = None):
        self.output_filter = output_filter or OutputSafetyFilter()

    def filter_stream(self, token_iter: Iterable[str]) -> Generator[str, None, None]:
        buffer = ""
        for token in token_iter:
            buffer += token
            while True:
                m = re.search(r"([.!?])\s+", buffer)
                if not m:
                    break
                end_idx = m.end()
                sent = buffer[:end_idx]
                buffer = buffer[end_idx:]
                res = self.output_filter.check(sent)
                if res.replaced:
                    yield res.text
                    return
                if res.text:
                    yield res.text + " "
        if buffer.strip():
            res = self.output_filter.check(buffer)
            if res.text:
                yield res.text
