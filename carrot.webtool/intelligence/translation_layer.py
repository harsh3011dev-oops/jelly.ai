"""
Zero-Training Hindi / Hinglish <-> English Translation Layer for PIET NOVA.

Architecture (no fine-tuning required):
1. Input detection (`detect_query_language`): detects Devanagari Hindi (`hi_deva`),
   Roman Hinglish (`hinglish`), or English (`en`, fast zero-latency passthrough).
2. Pre-LLM normalization (`to_english`):
   - Devanagari Hindi -> English via Sarvam-Translate (`sarvamai/sarvam-translate`).
   - Roman Hinglish   -> English via few-shot tuned `Qwen/Qwen2.5-3B-Instruct`
     (falls back to Sarvam-Translate in single-translator mode).
   - Preserves PIET acronyms, degree names, numbers, and coreference pronouns.
3. Core LLM / NOVA runs strictly in English (preserving grounding, routing, safety).
4. Post-LLM conversion (`to_hinglish`):
   - Converts English answers into Hindi via Sarvam-Translate (sentence-chunked for detail answers),
   - Restores exact PIET/technical proper nouns & colloquial Hinglish vocabulary,
   - Transliterates remaining Devanagari words into natural spoken Roman Hinglish,
   - Guards numbers, citations (`[1]`), code spans, URLs, and ensures 0 Devanagari leaks.
"""

from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple

logger = logging.getLogger("nova.translation")
REPO_ROOT = Path(__file__).resolve().parents[2]
IDIOMS_CSV_PATH = REPO_ROOT / "i18n" / "idioms.csv"
LOANWORDS_CSV_PATH = REPO_ROOT / "data_v2_1" / "team_sheets" / "loanwords.csv"
FIXED_REPLIES_I18N_CSV_PATH = REPO_ROOT / "data_v2_1" / "team_sheets" / "fixed_replies_hindi_hinglish.csv"

DEVA_RE = re.compile(r"[\u0900-\u097F]")
DEVA_SPAN_RE = re.compile(r"[\u0900-\u097F]+|[^\u0900-\u097F]+")
CODE_OR_URL_RE = re.compile(
    r"(`[^`]+`|https?://\S+|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b|"
    r"\b[\w.-]+\.(?:pdf|docx?|xlsx?|csv|json|py)\b)"
)
UNVERIFIED_BANNER_RE = re.compile(
    r"^>\s*⚠️?\s*Notice:\s*\[UNVERIFIED\s*-\s*PARAMETRIC KNOWLEDGE\]\s*\n>\s*This answer was generated from model training data without live retrieval verification\.\s*",
    re.IGNORECASE,
)
NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:[.,:]\d+)*(?:\s*(?:AM|PM|%))?\b", re.IGNORECASE)
CITATION_RE = re.compile(r"\[\d+\]")

# High-precision Roman-Hinglish detector (keeps pure English prompts untouched)
ROMAN_STRONG_RE = re.compile(
    r"\b(mujhe|muzhe|muze|mujhko|mera|meri|mere|tumhe|tumhara|humko|humara|hamara|aapka|aapki|aapke|aapko|"
    r"kya|kaise|kese|kitna|kitni|kitne|kahan|kahaan|kaha|kidhar|kaun|kon|kyun|kyon|kab|"
    r"kiski|kisko|kiska|kisne|kisse|baare|batana|btana|btao|smjhao|"
    r"uski|uska|uske|unka|unki|unke|iski|iska|iske|inki|"
    r"bhai|bhaiya|yaar|dost|batao|bataiye|bataye|sunao|samjhao|samjho|chahiye|padega|milega|milegi|"
    r"khulta|khulti|khulega|khulegi|band|chhutti|chutti|khana|paani|"
    r"nahi|nhi|haan|han|accha|acha|theek|thik|kuch|sab|kal|aaj|parso|subah|shaam|raat|"
    r"khelte|banate|khayega|khayegi|insan|insaan|hindi\s+mein|hinglish\s+mein|"
    r"aap|tum|main|vistar|poori|jankari)\b|"
    r"\bk\s+ba?re\b|\bba?re\s+m(?:ein)?\b|\bk\s+liye\b",
    re.IGNORECASE,
)
ROMAN_AUX_RE = re.compile(
    r"\b(hai|hain|ho|hun|hoon|hu|tha|thi|the|hoga|hogi|honge|"
    r"ki|ko|ka|ke|ne|se|pe|par|mein|me|tak|liye|saath|aur|ya|toh|bhi|"
    r"ek|kar|karo|karna|karenge|sakte|sakta|sakti|raha|rahi|rahe|wala|wali|mast)\b",
    re.IGNORECASE,
)

# Vocative filler cleanup on translated English questions so Tier-0/Router cues hit cleanly
TRANSLATED_FILLER_PREFIX_RE = re.compile(
    r"^(?:brother|bro|buddy|friend|yar|yaar|bhaiya|dude|hey\s+brother|hey\s+friend)\s*,\s*",
    re.IGNORECASE,
)

# Multi-turn few-shot messages for Roman Hinglish -> English on Qwen2.5-3B-Instruct
HINGLISH_TO_EN_MESSAGES: List[Dict[str, str]] = [
    {
        "role": "system",
        "content": (
            "You are a literal Hindi and Roman-Hinglish to English translator for an Indian college campus assistant (PIET).\n"
            "Rules:\n"
            "1. Output ONLY the clean English translation of the user's message. NEVER answer the question.\n"
            "2. Preserve pronouns and time words accurately ('uski'/'uska' = 'its'/'their', 'kal' = 'tomorrow' with future/holiday questions or 'yesterday' with past tense, 'aaj' = 'today', 'kya tum ... ho' = 'are you ...').\n"
            "3. Keep all proper nouns, numbers, degrees, and acronyms exact (PIET, BTech, MTech, CSE, BCA, MCA, MBA, CGPA, Wi-Fi, Jaipur, ChatGPT)."
        ),
    },
    {"role": "user", "content": "आप कौन हैं?"},
    {"role": "assistant", "content": "Who are you?"},
    {"role": "user", "content": "kya tum chatgpt ho?"},
    {"role": "assistant", "content": "Are you ChatGPT?"},
    {"role": "user", "content": "uski fees kitni hai?"},
    {"role": "assistant", "content": "How much is its fee?"},
    {"role": "user", "content": "kal chhutti hai kya?"},
    {"role": "assistant", "content": "Is tomorrow a holiday?"},
    {"role": "user", "content": "भाई कल लाइब्रेरी कितने बजे खुलेगी?"},
    {"role": "assistant", "content": "What time will the library open tomorrow?"},
    {"role": "user", "content": "PIET college ki BTech CSE ki fees kitni hai?"},
    {"role": "assistant", "content": "How much is the BTech CSE fee at PIET college?"},
    {"role": "user", "content": "mujhe 2nd year ka timetable chahiye"},
    {"role": "assistant", "content": "I need the 2nd year timetable."},
    {"role": "user", "content": "yaar m bore ho raha hu"},
    {"role": "assistant", "content": "I am getting bored."},
    {"role": "user", "content": "mujhe confusion ho rahi hai"},
    {"role": "assistant", "content": "I am feeling confused."},
    {"role": "user", "content": "Prof. Sharma kis department mein hain?"},
    {"role": "assistant", "content": "Which department is Prof. Sharma in?"},
    {"role": "user", "content": "college mein total kitni B.Tech seats hain?"},
    {"role": "assistant", "content": "How many total B.Tech seats are there at the college?"},
]

# Formal Devanagari Hindi -> Natural Spoken Hinglish replacements (applied before phonetic Romanization)
DEVA_PHRASE_MAP: Dict[str, str] = {
    "जेली": "Jelly",
    "पूर्णिमा इंस्टीट्यूट ऑफ इंजीनियरिंग एंड टेक्नोलॉजी": "Poornima Institute of Engineering and Technology",
    "पी.आई.ई.टी.": "PIET",
    "पीआईईटी": "PIET",
    "आई.एन.आर.": "INR",
    "बी.टेक": "B.Tech",
    "बी.टेक.": "B.Tech",
    "बीटेक": "B.Tech",
    "एम.टेक": "M.Tech",
    "एम.टेक.": "M.Tech",
    "सी.एस.ई.": "CSE",
    "सीएसई": "CSE",
    "बी.सी.ए.": "BCA",
    "एम.सी.ए.": "MCA",
    "एम.बी.ए.": "MBA",
    "वाई-फाई": "Wi-Fi",
    "वाईफाई": "Wi-Fi",
    "ए.आई.": "AI",
    "कंप्यूटर साइंस": "Computer Science",
    "कंप्यूटर विज्ञान": "Computer Science",
    "सॉफ्टवेयर इंजीनियरिंग": "Software Engineering",
    "ट्यूशन फीस": "tuition fee",
    "प्रति वर्ष": "per year",
    "नई दिल्ली": "New Delhi",
    "संयुक्त राज्य": "United States",
    "गर्म ग्रीष्मकाल": "garam garmi",
    "ठंडी सर्दियाँ": "thandi sardi",
    "ठंडी सर्दियां": "thandi sardi",
    "कैंपस असिस्टेंट": "Campus Assistant",
    "असत्यापित": "unverified",
}

DEVA_WORD_MAP: Dict[str, str] = {
    # Pronouns & helpers
    "मैं": "main", "मेरा": "mera", "मेरी": "meri", "मेरे": "mere", "मुझे": "mujhe",
    "हम": "hum", "हमारा": "humara", "हमारी": "humari", "हमारे": "humare", "हमें": "humein",
    "आप": "aap", "आपका": "aapka", "आपकी": "aapki", "आपके": "aapke", "आपको": "aapko",
    "तुम": "tum", "तुम्हारा": "tumhara", "तुम्हें": "tumhe",
    "वह": "woh", "यह": "yeh", "ये": "ye", "वे": "we",
    "इस": "is", "इसकी": "iski", "इसका": "iska", "इसके": "iske", "इसमें": "ismein",
    "उस": "us", "उसकी": "uski", "उसका": "uska", "उसके": "uske", "उसमें": "usmein",
    "जिसमें": "jismein", "जिसकी": "jiski", "जिसका": "jiska", "जिसके": "jiske",
    "अपने": "apne", "अपना": "apna", "अपनी": "apni",
    "किसी": "kisi", "कोई": "koi", "कुछ": "kuch", "सभी": "sabhi", "सब": "sab",
    "है": "hai", "हैं": "hain", "हूँ": "hoon", "हूं": "hoon", "हो": "ho",
    "था": "tha", "थी": "thi", "थे": "the", "थीं": "thin",
    "होंगे": "honge", "होगा": "hoga", "होगी": "hogi",
    "नहीं": "nahi", "ना": "na", "न": "na", "मत": "mat", "हाँ": "haan", "हां": "haan",
    "में": "mein", "से": "se", "को": "ko", "का": "ka", "की": "ki", "के": "ke", "ने": "ne",
    "पर": "par", "तक": "tak", "लिए": "liye", "साथ": "saath", "द्वारा": "dwara", "बारे": "baare",
    "और": "aur", "या": "ya", "तो": "toh", "भी": "bhi", "ही": "hi", "कि": "ki", "जो": "jo",
    "जबकि": "jabki", "लेकिन": "lekin", "परंतु": "par", "इसलिए": "isliye", "ताकि": "taaki",
    "क्योंकि": "kyunki", "अगर": "agar", "यदि": "agar", "जब": "jab", "तब": "tab",
    "क्या": "kya", "कब": "kab", "कहाँ": "kahan", "कहां": "kahan", "कैसे": "kaise", "क्यों": "kyun", "कौन": "kaun",
    "अभी": "abhi", "यहाँ": "yahan", "यहा": "yahan", "वहाँ": "wahan", "वहां": "wahan", "जहाँ": "jahan", "जहां": "jahan",
    "कल": "kal", "आज": "aaj", "सुबह": "subah", "शाम": "shaam", "दोपहर": "dopahar", "रात": "raat",
    "खुलता": "khulta", "खुलती": "khulti", "खुलते": "khulte", "बंद": "band",
    "होता": "hota", "होती": "hoti", "होते": "hote", "जाता": "jaata", "जाती": "jaati", "जाते": "jaate",
    "रहा": "raha", "रही": "rahi", "रहे": "rahe", "रहता": "rehta", "रहती": "rehti", "रहते": "rehte",
    "कर": "kar", "करें": "karein", "करना": "karna", "करने": "karne", "करते": "karte", "करती": "karti", "कराने": "karane",
    "सकते": "sakte", "सकता": "sakta", "सकती": "sakti", "सकें": "saken", "चाहिए": "chahiye",
    "मिलता": "milta", "मिलती": "milti", "मिली": "mili", "मिला": "mila", "मिले": "mile", "मिलने": "milne",
    "माफ़": "maaf", "कृपया": "please", "दोस्त": "dost", "दोस्तों": "doston",
    "बनाया": "banaya", "बनाई": "banayi", "बनाए": "banaye", "बनाने": "banane", "बदलने": "badalne", "समझाने": "samjhane",
    "बातचीत": "baat-cheet", "बात": "baat", "पढ़ाई": "padhai", "हद": "had", "हमेशा": "hamesha", "तैयार": "taiyar",
    "नई": "nayi", "कई": "kai", "गई": "gayi", "रही": "rahi", "आदि": "etc.", "अनुरोध": "request", "मददगार": "helpful", "बजाय": "bajay",
    "बहुत": "bahut", "अच्छा": "accha", "अच्छी": "acchi", "ज़्यादा": "zyada", "अधिक": "zyada", "कम": "kam",
    "बड़ा": "bada", "छोटा": "chhota", "गर्म": "garam", "ठंडी": "thandi", "बारिश": "baarish",
    "एक": "ek", "दो": "do", "तीन": "teen", "चार": "chaar", "पाँच": "paanch", "पांच": "paanch",
    "भारत": "India", "भारतीय": "Indian", "पास": "paas", "बना": "bana", "दिया": "diya", "किया": "kiya", "गया": "gaya",
    "बाद": "baad", "पहले": "pehle", "अनुसार": "anusar", "शामिल": "shamil", "जैसे": "jaise", "केवल": "sirf",
    # Colloquial Hinglish English-loanword upgrades (avoids overly Sanskritized terms)
    "पुस्तकालय": "library", "महाविद्यालय": "college", "विश्वविद्यालय": "university", "विद्यालय": "college",
    "कॉलेज": "college", "कैंपस": "campus", "गाइड": "guide", "कंप्यूटर": "computer", "इंजीनियरिंग": "engineering", "टेक्नोलॉजी": "technology",
    "प्रौद्योगिकी": "technology", "विज्ञान": "science", "आधिकारिक": "official", "कार्यालय": "office", "ऑफिस": "office",
    "सहायक": "assistant", "असिस्टेंट": "assistant", "जानकारी": "information", "सूचना": "information",
    "उपलब्ध": "available", "सत्यापित": "verified", "रिकॉर्ड": "records", "खाते": "account", "खाता": "account",
    "कर्मचारी": "staff", "स्टाफ": "staff", "पासवर्ड": "password", "साझा": "share", "संपर्क": "contact",
    "सुरक्षित": "safe", "रखने": "rakhne", "पायथन": "Python", "टपल": "tuple", "टपल्स": "tuples", "टुपल्स": "tuples", "सूची": "list", "लिस्ट्स": "lists",
    "परिवर्तनीय": "mutable", "अपरिवर्तनीय": "immutable", "निर्माण": "creation", "स्थिर": "fixed",
    "वस्तुओं": "items", "आइटम": "items", "आइटमों": "items", "तत्वों": "elements", "संग्रह": "collection",
    "चीजों": "cheezon", "चीज़ों": "cheezon", "विकसित": "developed", "प्रमुख": "main", "अंतर": "difference",
    "तकनीक": "tech", "गणित": "math", "शाखाओं": "branches", "शाखा": "branch", "प्रथम": "1st", "कुल": "total",
    "छात्रावास": "hostel", "परिवहन": "transport", "वैकल्पिक": "optional", "ट्यूशन": "tuition", "निधि": "fund", "स्रोत": "Source",
    "बदल": "badal", "छात्रों": "students", "छात्र": "student", "विद्यार्थियों": "students",
    "शुल्क": "fee", "फीस": "fee", "रुपये": "rupees", "वार्षिक": "annual", "वर्ष": "saal", "साल": "saal",
    "ग्रीष्मकाल": "summer", "सर्दियाँ": "winter", "सर्दियां": "winter", "मानसून": "monsoon", "मौसम": "weather",
    "इतिहास": "history", "महत्वपूर्ण": "important", "घटनाओं": "events", "शहर": "city", "स्थापित": "established", "स्थापना": "establishment",
    "ब्रिटिश": "British", "शासन": "rule", "दौरान": "dauran", "राष्ट्रीय": "National", "कांग्रेस": "Congress", "पार्टी": "Party",
    "महात्मा": "Mahatma", "गांधी": "Gandhi", "जन्मस्थान": "birthplace", "अर्थ": "meaning", "राजधानी": "capital",
    "नोवा": "NOVA", "रोबोट": "robot", "सिस्टम": "system", "डेटा": "data", "इंटरनेट": "internet",
    "सोमवार": "Monday", "मंगलवार": "Tuesday", "बुधवार": "Wednesday", "गुरुवार": "Thursday",
    "शुक्रवार": "Friday", "शनिवार": "Saturday", "रविवार": "Sunday",
    "जनवरी": "January", "फरवरी": "February", "मार्च": "March", "अप्रैल": "April",
    "मई": "May", "जून": "June", "जुलाई": "July", "अगस्त": "August",
    "सितंबर": "September", "अक्टूबर": "October", "नवंबर": "November", "दिसंबर": "December",
}

_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "d", "ढ़": "dh", "फ़": "f",
}
_VOWELS_IND = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "अं": "an", "अः": "ah",
}
_MATRAS = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ं": "n", "ँ": "n", "ः": "h",
    "ॉ": "o", "ॅ": "e", "़": "",
}
_LABIALS = {"प", "फ", "ब", "भ", "म"}


def load_idioms(path: Optional[Path] = None) -> List[Tuple[str, str]]:
    p = Path(path) if path else IDIOMS_CSV_PATH
    if not p.exists():
        return []
    pairs: List[Tuple[str, str]] = []
    try:
        with p.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                src = (row.get("hinglish") or "").strip()
                tgt = (row.get("english_meaning") or "").strip()
                if src and tgt:
                    pairs.append((src, tgt))
    except Exception as e:
        logger.warning(f"Failed reading idioms CSV {p}: {e}")
    return sorted(pairs, key=lambda kv: -len(kv[0]))


def normalize_hinglish_idioms(text: str, idioms: Optional[Sequence[Tuple[str, str]]] = None) -> Tuple[str, bool]:
    """Deterministically expand colloquial Hinglish idioms from i18n/idioms.csv before translation."""
    pairs = list(idioms) if idioms is not None else load_idioms()
    cur = text.strip()
    changed = False
    for src, tgt in pairs:
        pat = re.compile(rf"\b{re.escape(src)}\b", re.IGNORECASE)
        if pat.search(cur):
            cur = pat.sub(tgt, cur)
            changed = True
    return cur, changed


def load_protected_loanwords(path: Optional[Path] = None) -> List[str]:
    p = Path(path) if path else LOANWORDS_CSV_PATH
    words = ["Jelly", "PIET", "B.Tech", "M.Tech", "MCA", "MBA", "BBA", "BCA", "B.Pharm", "CSE", "AIML", "AIDS", "ECE", "HOD"]
    if p.exists():
        try:
            with p.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    w = (row.get("word") or "").strip()
                    keep = (row.get("keep_as_english") or "yes").strip().lower()
                    if w and keep in {"yes", "true", "1"}:
                        words.append(w)
        except Exception as e:
            logger.warning(f"Failed reading loanwords CSV {p}: {e}")
    # Longest first, deduplicated case-insensitively
    seen = set()
    out = []
    for w in sorted(words, key=lambda x: -len(x)):
        if w.lower() not in seen:
            seen.add(w.lower())
            out.append(w)
    return out


def load_fixed_replies_i18n(path: Optional[Path] = None) -> Dict[str, Dict[str, str]]:
    p = Path(path) if path else FIXED_REPLIES_I18N_CSV_PATH
    if not p.exists():
        return {}
    out: Dict[str, Dict[str, str]] = {}
    try:
        with p.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                k = (row.get("intent_key") or "").strip()
                if k:
                    out[k] = {
                        "en": (row.get("english_reply") or "").strip(),
                        "hi_deva": (row.get("hindi_deva") or "").strip(),
                        "hinglish": (row.get("roman_hinglish") or "").strip(),
                    }
    except Exception as e:
        logger.warning(f"Failed reading i18n fixed replies CSV {p}: {e}")
    return out


def roman_to_deva_rule(text: str) -> str:
    """Lightweight deterministic Roman-to-Devanagari mapper for small Hi->En NMT sanity/fallback evaluation."""
    tok_map = {
        "kya": "क्या", "kaise": "कैसे", "kese": "कैसे", "kaun": "कौन", "kon": "कौन", "kahan": "कहाँ", "kab": "कब", "kyun": "क्यों",
        "kitna": "कितना", "kitni": "कितनी", "kitne": "कितने", "aap": "आप", "tum": "तुम", "main": "मैं", "hum": "हम",
        "mera": "मेरा", "meri": "मेरी", "mere": "मेरे", "mujhe": "मुझे", "muzhe": "मुझे", "hamara": "हमारा",
        "hai": "है", "hain": "हैं", "ho": "हो", "hoon": "हूँ", "hu": "हूँ", "tha": "था", "thi": "थी", "the": "थे",
        "nahi": "नहीं", "nhi": "नहीं", "haan": "हाँ", "accha": "अच्छा", "theek": "ठीक", "batao": "बताओ",
        "samjhao": "समझाओ", "chahiye": "चाहिए", "milega": "मिलेगा", "khulta": "खुलता", "band": "बंद",
        "kal": "कल", "aaj": "आज", "subah": "सुबह", "shaam": "शाम", "bhai": "भाई", "yaar": "यार",
        "ka": "का", "ki": "की", "ke": "के", "ko": "को", "se": "से", "mein": "में", "me": "में", "par": "पर",
        "aur": "और", "ya": "या", "toh": "तो", "bhi": "भी", "bahut": "बहुत", "kam": "कम", "zyada": "ज़्यादा",
        "paani": "पानी", "khana": "खाना", "fees": "फीस", "fee": "फीस", "chhutti": "छुट्टी",
    }
    words = text.split()
    out = []
    for w in words:
        m = re.match(r"^([^a-zA-Z0-9]*)([a-zA-Z0-9'-]+)([^a-zA-Z0-9]*)$", w)
        if m:
            pre, core, suf = m.groups()
            repl = tok_map.get(core.lower(), core)
            out.append(f"{pre}{repl}{suf}")
        else:
            out.append(w)
    return " ".join(out)


def detect_query_language(text: str) -> str:
    """
    Detect user input language/script cleanly without disturbing English queries.
    Low-confidence mixed text with Hindi cue words resolves to 'hinglish', else 'en'.
    """
    if not text or not text.strip():
        return "en"
    if DEVA_RE.search(text):
        return "hi_deva"
    strong = len(ROMAN_STRONG_RE.findall(text))
    aux = len(ROMAN_AUX_RE.findall(text))
    if strong >= 2:
        return "hinglish"
    if strong == 1 and aux >= 1:
        return "hinglish"
    if strong == 1 and len(text.split()) <= 6:
        return "hinglish"
    if aux >= 2 and len(text.split()) <= 8:
        return "hinglish"
    if aux >= 3:
        return "hinglish"
    return "en"


def _transliterate_deva_word(word: str) -> str:
    """Convert one Devanagari token into clean phonetic Roman Hinglish."""
    if word in DEVA_WORD_MAP:
        return DEVA_WORD_MAP[word]

    chars = list(word)
    out: List[str] = []
    i = 0
    n = len(chars)
    while i < n:
        ch = chars[i]
        # Merge two-char nukta consonants (e.g. फ + ़ -> फ़)
        if i + 1 < n and chars[i + 1] == "़" and (ch + "़") in _CONSONANTS:
            ch = ch + "़"
            step_base = 2
        else:
            step_base = 1

        if ch in _VOWELS_IND:
            out.append(_VOWELS_IND[ch])
            i += step_base
        elif ch in _CONSONANTS:
            cons = _CONSONANTS[ch]
            nxt_idx = i + step_base
            nxt = chars[nxt_idx] if nxt_idx < n else ""
            if nxt == "्":
                out.append(cons)
                i = nxt_idx + 1
            elif nxt in _MATRAS:
                if nxt in {"ं", "ँ"}:
                    nasal_target = chars[nxt_idx + 1] if nxt_idx + 1 < n else ""
                    nasal = "m" if nasal_target in _LABIALS else "n"
                    out.append(cons + ("a" + nasal if cons else nasal))
                    i = nxt_idx + 1
                else:
                    out.append(cons + _MATRAS[nxt])
                    i = nxt_idx + 1
                    while i < n and chars[i] in {"ं", "ँ", "़"}:
                        if chars[i] in {"ं", "ँ"}:
                            nasal_target = chars[i + 1] if i + 1 < n else ""
                            out.append("m" if nasal_target in _LABIALS else "n")
                        i += 1
            else:
                is_word_end = nxt_idx >= n
                # Drop trailing inherent schwa on multi-syllable words; drop before consonant+long vowel
                if is_word_end and out:
                    out.append(cons)
                else:
                    out.append(cons + "a")
                i = nxt_idx
        elif ch in {"ं", "ँ"}:
            nxt_ch = chars[i + 1] if i + 1 < n else ""
            out.append("m" if nxt_ch in _LABIALS else "n")
            i += step_base
        elif ch in _MATRAS:
            out.append(_MATRAS[ch])
            i += step_base
        elif ch == "।":
            out.append(".")
            i += step_base
        elif ch != "्":
            out.append(ch)
            i += step_base
        else:
            i += step_base
    return "".join(out)


def deva_to_hinglish(deva_text: str, source_en: str = "") -> str:
    """
    Convert Devanagari Hindi (optionally code-mixed with English) into natural Roman Hinglish,
    restoring PIET/technical terms, preserving numbers/citations/URLs, and leaving zero Devanagari.
    """
    if not deva_text:
        return ""
    text = deva_text.replace("।", ".")
    # Multi-word phrase normalization before token transliteration
    for hi_phrase, eng_phrase in sorted(DEVA_PHRASE_MAP.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(hi_phrase, eng_phrase)

    # Restore casing of English acronyms from source_en if Sarvam lowercased them
    if source_en:
        for acr in re.findall(r"\b[A-Z][A-Z0-9&-]{1,8}\b", source_en):
            text = re.sub(rf"\b{re.escape(acr)}\b", acr, text, flags=re.IGNORECASE)

    parts = DEVA_SPAN_RE.findall(text)
    converted: List[str] = []
    for part in parts:
        if DEVA_RE.search(part):
            converted.append(_transliterate_deva_word(part))
        else:
            converted.append(part)

    joined = "".join(converted)
    # Clean redundant "baje" after AM/PM ("8:30 AM baje" -> "8:30 AM") and spacing artifacts
    joined = re.sub(r"\b(AM|PM)\s+baje\b", r"\1", joined, flags=re.IGNORECASE)
    joined = re.sub(r"(\d)\s+baje\b", r"\1 baje", joined)
    joined = re.sub(r"\s{2,}", " ", joined)
    joined = re.sub(r"\s+([.,!?;:])", r"\1", joined)
    joined = re.sub(r"\.\.+", ".", joined)
    return joined.strip()


_ABBREV_DOT_RE = re.compile(
    r"\b(Prof|Dr|Mr|Ms|Mrs|B\.E|B\.Tech|M\.Tech|Ph\.D|B\.Pharm|M\.Pharm|Sr|Jr|Rs|No|etc|e\.g|i\.e)\.",
    re.IGNORECASE,
)


def split_sentences_safe(text: str) -> List[str]:
    """Split text into sentences without breaking abbreviations like Dr., B.Tech., or No."""
    clean = (text or "").strip()
    if not clean:
        return []
    prot = _ABBREV_DOT_RE.sub(r"\1<DOT>", clean)
    parts = [p.replace("<DOT>", ".").strip() for p in re.split(r"(?<=[.!?])\s+", prot) if p.strip()]
    return parts or [clean]


def _split_into_translation_chunks(text: str, max_chars: int = 240, per_sentence: bool = True) -> List[str]:
    """Split answers cleanly sentence-by-sentence (so TTS can begin after sentence 1) respecting abbreviations."""
    clean = text.strip()
    if not clean:
        return []
    sentences = split_sentences_safe(clean)
    if per_sentence:
        return sentences
    if len(clean) <= max_chars:
        return [clean]
    chunks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for sent in sentences:
        if cur and cur_len + len(sent) + 1 > max_chars:
            chunks.append(" ".join(cur))
            cur = [sent]
            cur_len = len(sent)
        else:
            cur.append(sent)
            cur_len += len(sent) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks


_PROTECTED_TERMS_RE: Optional[re.Pattern] = None


def _get_protected_terms_regex() -> re.Pattern:
    global _PROTECTED_TERMS_RE
    if _PROTECTED_TERMS_RE is None:
        terms = load_protected_loanwords()
        # Protect multi-word & acronyms verbatim, plus single-word technical/campus terms (>=4 chars)
        escaped = [re.escape(t) for t in terms if len(t) >= 2]
        pat = (
            r"`[^`]+`|https?://\S+|\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b|"
            r"\b[\w.-]+\.(?:pdf|docx?|xlsx?|csv|json|py)\b|"
            r"\[\d+\]|"
            r"(?:INR|Rs\.?|₹)\s*\d[\d,]*(?:\.\d+)?|\b\d{4}-\d{2,4}\b"
        )
        if escaped:
            pat += r"|\b(?:" + "|".join(escaped) + r")\b"
        _PROTECTED_TERMS_RE = re.compile(pat, re.IGNORECASE)
    return _PROTECTED_TERMS_RE


def _protect_technical_spans(text: str, protect_loanwords: bool = False) -> Tuple[str, List[str]]:
    """Replace inline code, URLs, emails, and optional protected terms/rupees/citations with __T{i}__ placeholders."""
    saved: List[str] = []

    def _repl(match: re.Match) -> str:
        idx = len(saved)
        saved.append(match.group(0))
        return f"__T{idx}__"

    regex = _get_protected_terms_regex() if protect_loanwords else CODE_OR_URL_RE
    return regex.sub(_repl, text), saved


def _restore_technical_spans(text: str, saved: Sequence[str]) -> str:
    for idx, val in enumerate(saved):
        text = re.sub(rf"_{{1,2}}\s*(?:T|टी|ti)\s*{idx}\s*_{{1,2}}|__\s*(?:T|टी|ti)\s*{idx}(?!\d)", lambda _: val, text, flags=re.IGNORECASE)
    return text


class TranslatorBackend(Protocol):
    """Minimal chat-completion interface for any local or remote translator engine."""

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 240, temperature: float = 0.0) -> str:
        ...


class HFModelTranslatorBackend:
    """In-process HuggingFace Transformers chat backend (zero training, lazy-loaded on first use)."""

    def __init__(self, model_id: str, device_map: str = "auto", lazy: bool = True):
        self.model_id = model_id
        self.device_map = device_map
        self._torch = None
        self.tokenizer = None
        self.model = None
        self.call_stats: List[Dict[str, object]] = []
        if not lazy:
            self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        kwargs = {"dtype": torch.bfloat16, "device_map": self.device_map}
        if "qwen" in self.model_id.lower():
            kwargs["use_kernels"] = False
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
        self.model.eval()

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 240, temperature: float = 0.0) -> str:
        import time as _time
        self._ensure_loaded()
        t0 = _time.monotonic()
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
        ptok = int(enc["input_ids"].shape[1])
        gen_kwargs = {
            **enc,
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = temperature
        with self._torch.no_grad():
            out = self.model.generate(**gen_kwargs)
        gtok = int(out[0][ptok:].shape[0])
        self.call_stats.append({
            "kind": f"translate:{self.model_id}",
            "prompt_tokens": ptok,
            "completion_tokens": gtok,
            "duration_s": round(_time.monotonic() - t0, 4),
        })
        return self.tokenizer.decode(out[0][ptok:], skip_special_tokens=True).strip()


class HelsinkiTranslatorBackend:
    """Pi-sized CPU Seq2Seq translator backend (Helsinki-NLP opus-mt / IndicTrans2 compatible, int8 CPU quantized)."""

    def __init__(self, hi_to_en_id: str = "Helsinki-NLP/opus-mt-hi-en", en_to_hi_id: str = "Helsinki-NLP/opus-mt-en-hi", quantize_int8: bool = True, lazy: bool = True):
        self.hi_to_en_id = hi_to_en_id
        self.en_to_hi_id = en_to_hi_id
        self.quantize_int8 = quantize_int8
        self._models: Dict[str, Tuple[object, object]] = {}
        self.call_stats: List[Dict[str, object]] = []
        if not lazy:
            self._load_dir("hi_en")
            self._load_dir("en_hi")

    def _load_dir(self, direction: str):
        if direction in self._models:
            return self._models[direction]
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, MarianMTModel, MarianTokenizer

        mid = self.hi_to_en_id if direction == "hi_en" else self.en_to_hi_id
        if "opus-mt" in mid.lower() or "marian" in mid.lower():
            tok = MarianTokenizer.from_pretrained(mid)
            mod = MarianMTModel.from_pretrained(mid)
        else:
            tok = AutoTokenizer.from_pretrained(mid)
            mod = AutoModelForSeq2SeqLM.from_pretrained(mid)
        mod.eval()
        if self.quantize_int8:
            mod = torch.ao.quantization.quantize_dynamic(mod, {torch.nn.Linear}, dtype=torch.qint8)
        self._models[direction] = (tok, mod)
        return tok, mod

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 240, temperature: float = 0.0) -> str:
        import time as _time
        import torch

        t0 = _time.monotonic()
        sys_txt = (messages[0]["content"] if len(messages) > 1 else "").lower()
        direction = "en_hi" if "to hindi" in sys_txt else "hi_en"
        tok, mod = self._load_dir(direction)
        src_txt = messages[-1]["content"]
        if direction == "hi_en" and not DEVA_RE.search(src_txt):
            src_txt = roman_to_deva_rule(src_txt)
        enc = tok([src_txt], return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            out = mod.generate(**enc, max_new_tokens=max_tokens)
        res = tok.decode(out[0], skip_special_tokens=True).strip()
        self.call_stats.append({
            "kind": f"translate:{direction}",
            "prompt_tokens": int(enc["input_ids"].shape[1]),
            "completion_tokens": int(out[0].shape[0]),
            "duration_s": round(_time.monotonic() - t0, 4),
        })
        return res


class OpenAICompatTranslatorBackend:
    """HTTP `/v1/chat/completions` client backend (e.g. dedicated llama-server / vLLM translator)."""

    def __init__(self, model_name: str, base_url: str, timeout: int = 60):
        import requests

        self.model_name = model_name
        url = base_url.rstrip("/")
        self.chat_url = f"{url}/chat/completions" if url.endswith("/v1") else f"{url}/v1/chat/completions"
        self.timeout = timeout
        self.session = requests.Session()
        self.call_stats: List[Dict[str, object]] = []

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 240, temperature: float = 0.0) -> str:
        import time as _time
        t0 = _time.monotonic()
        resp = self.session.post(
            self.chat_url,
            json={
                "model": self.model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        rj = resp.json()
        usage = rj.get("usage") or {}
        self.call_stats.append({
            "kind": f"translate:{self.model_name}",
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "duration_s": round(_time.monotonic() - t0, 4),
        })
        return rj["choices"][0]["message"]["content"].strip()


@dataclass
class TranslationResult:
    text: str
    detected_language: str
    translated: bool
    deva_intermediate: Optional[str] = None
    missing_numbers: List[str] = field(default_factory=list)


class BilingualTranslationLayer:
    """
    Zero-training bilingual middleware:
      Hindi / Roman-Hinglish -> English -> (Main LLM / NOVA) -> Roman Hinglish.
    """

    def __init__(
        self,
        deva_backend: Optional[TranslatorBackend] = None,
        hinglish_backend: Optional[TranslatorBackend] = None,
        fallback_fn: Optional[Callable[[str, str], str]] = None,
        max_tokens: int = 240,
    ):
        self.deva_backend = deva_backend
        self.hinglish_backend = hinglish_backend or deva_backend
        self.fallback_fn = fallback_fn
        self.max_tokens = max_tokens

    @classmethod
    def from_local_hf(
        cls,
        sarvam_model_id: str = "sarvamai/sarvam-translate",
        hinglish_model_id: Optional[str] = "Qwen/Qwen2.5-3B-Instruct",
        single_translator: bool = False,
        max_tokens: int = 240,
        translator_mode: str = "large",
    ) -> "BilingualTranslationLayer":
        """Load zero-training translator backends lazily ('large' = Sarvam+Qwen3B, 'small' = Helsinki CPU int8)."""
        if translator_mode == "small":
            return cls.from_small(max_tokens=max_tokens)
        sarvam = HFModelTranslatorBackend(sarvam_model_id, lazy=True)
        hinglish = sarvam if (single_translator or not hinglish_model_id) else HFModelTranslatorBackend(hinglish_model_id, lazy=True)
        return cls(deva_backend=sarvam, hinglish_backend=hinglish, max_tokens=max_tokens)

    @classmethod
    def from_small(
        cls,
        hi_to_en_id: str = "Helsinki-NLP/opus-mt-hi-en",
        en_to_hi_id: str = "Helsinki-NLP/opus-mt-en-hi",
        max_tokens: int = 240,
    ) -> "BilingualTranslationLayer":
        small_be = HelsinkiTranslatorBackend(hi_to_en_id=hi_to_en_id, en_to_hi_id=en_to_hi_id, lazy=True)
        return cls(deva_backend=small_be, hinglish_backend=small_be, max_tokens=max_tokens)

    @classmethod
    def from_http(
        cls,
        sarvam_base_url: str,
        sarvam_model: str = "sarvam-translate",
        hinglish_base_url: Optional[str] = None,
        hinglish_model: Optional[str] = None,
        max_tokens: int = 240,
    ) -> "BilingualTranslationLayer":
        sarvam = OpenAICompatTranslatorBackend(model_name=sarvam_model, base_url=sarvam_base_url)
        hinglish = (
            OpenAICompatTranslatorBackend(model_name=hinglish_model or sarvam_model, base_url=hinglish_base_url)
            if hinglish_base_url
            else sarvam
        )
        return cls(deva_backend=sarvam, hinglish_backend=hinglish, max_tokens=max_tokens)

    def to_english(self, user_text: str, force: bool = False) -> TranslationResult:
        """Translate Devanagari Hindi or Roman Hinglish into clean English. English passes through unchanged."""
        lang = detect_query_language(user_text)
        if lang == "en" and not force:
            return TranslationResult(text=user_text, detected_language="en", translated=False)

        norm_text, idiom_matched = normalize_hinglish_idioms(user_text.strip())
        if idiom_matched and detect_query_language(norm_text) == "en":
            return TranslationResult(text=norm_text, detected_language=lang, translated=True)

        # Protect URLs/emails/code on inbound queries without masking names, degrees, or domain nouns
        shielded, spans = _protect_technical_spans(norm_text, protect_loanwords=False)
        if lang == "hi_deva" and self.deva_backend is not None:
            msgs = [
                {"role": "system", "content": "Translate the text below to English."},
                {"role": "user", "content": shielded},
            ]
            raw_en = self.deva_backend.chat(msgs, max_tokens=self.max_tokens, temperature=0.0)
        elif self.hinglish_backend is not None:
            if self.hinglish_backend is self.deva_backend:
                msgs = [
                    {"role": "system", "content": "Translate the text below to English."},
                    {"role": "user", "content": shielded},
                ]
            else:
                msgs = HINGLISH_TO_EN_MESSAGES + [{"role": "user", "content": shielded}]
            raw_en = self.hinglish_backend.chat(msgs, max_tokens=self.max_tokens, temperature=0.0)
        elif self.fallback_fn is not None:
            raw_en = self.fallback_fn(shielded, "en")
        else:
            logger.warning("No translation backend configured; passing raw text through.")
            return TranslationResult(text=user_text, detected_language=lang, translated=False)

        cleaned = _restore_technical_spans(raw_en, spans).strip()
        # Strip casual vocative intros ("Brother, ", "Yar, ") so router/Tier-0 cues match directly
        stripped = TRANSLATED_FILLER_PREFIX_RE.sub("", cleaned)
        if stripped:
            cleaned = stripped[0].upper() + stripped[1:] if len(stripped) > 1 else stripped.upper()
        # Preserve CSE if Devanagari 'सीएसई' was rendered loosely as 'CS'
        if "सीएसई" in user_text:
            cleaned = re.sub(r"\bCS\b", "CSE", cleaned)
        return TranslationResult(text=cleaned, detected_language=lang, translated=True)

    def to_hindi(self, english_text: str, source_lang: str = "hi_deva") -> TranslationResult:
        """Convert English answer sentence-by-sentence to Devanagari Hindi (Mirror Rule), restoring protected terms/numbers/citations."""
        if not english_text or not english_text.strip():
            return TranslationResult(text=english_text, detected_language=source_lang, translated=False)
        if self.deva_backend is None and self.fallback_fn is None:
            return TranslationResult(text=english_text, detected_language=source_lang, translated=False)

        banner_prefix = ""
        body_text = english_text.strip()
        if UNVERIFIED_BANNER_RE.match(body_text):
            body_text = UNVERIFIED_BANNER_RE.sub("", body_text).strip()
            banner_prefix = "> नोट: [सामान्य ज्ञान - लाइव वेरिफिकेशन नहीं]\n\n"

        sentences = _split_into_translation_chunks(body_text, per_sentence=True)
        deva_parts: List[str] = []
        for sent in sentences:
            shielded, spans = _protect_technical_spans(sent, protect_loanwords=True)
            if self.deva_backend is not None:
                msgs = [
                    {"role": "system", "content": "Translate the text below to Hindi."},
                    {"role": "user", "content": shielded},
                ]
                deva_chunk = self.deva_backend.chat(msgs, max_tokens=max(self.max_tokens, len(sent) // 2 + 80), temperature=0.0)
            else:
                deva_chunk = self.fallback_fn(shielded, "hi")  # type: ignore[misc]
            deva_parts.append(_restore_technical_spans(deva_chunk, spans))

        deva_full = re.sub(r"\s{2,}", " ", " ".join(deva_parts).strip())
        if not deva_full:
            deva_full = body_text or english_text.strip()
        if banner_prefix:
            deva_full = f"{banner_prefix}{deva_full}"
        expected_nums = NUMBER_TOKEN_RE.findall(english_text)
        missing_nums = [n for n in expected_nums if n.lower() not in deva_full.lower()]
        expected_cites = CITATION_RE.findall(english_text)
        missing_cites = [c for c in expected_cites if c not in deva_full]
        if missing_cites:
            deva_full = f"{deva_full.rstrip('.।')} {' '.join(missing_cites)}."
        return TranslationResult(
            text=deva_full,
            detected_language=source_lang,
            translated=True,
            deva_intermediate=deva_full,
            missing_numbers=missing_nums,
        )

    def translate_outbound(self, english_text: str, target_lang: str) -> TranslationResult:
        """Mirror rule router: en->en verbatim, hi_deva->Devanagari Hindi, hinglish->Roman Hinglish."""
        if target_lang == "en":
            return TranslationResult(text=english_text, detected_language="en", translated=False)
        if target_lang == "hi_deva":
            return self.to_hindi(english_text, source_lang="hi_deva")
        return self.to_hinglish(english_text, source_lang="hinglish")

    def to_hinglish(self, english_text: str, source_lang: str = "hinglish") -> TranslationResult:
        """
        Convert an English answer into clean spoken Roman Hinglish while guarding numbers,
        citations, URLs, code blocks, loanwords, and stripping any stray Devanagari characters.
        """
        if not english_text or not english_text.strip():
            return TranslationResult(text=english_text, detected_language=source_lang, translated=False)
        if self.deva_backend is None and self.fallback_fn is None:
            return TranslationResult(text=english_text, detected_language=source_lang, translated=False)

        banner_prefix = ""
        body_text = english_text.strip()
        if UNVERIFIED_BANNER_RE.match(body_text):
            body_text = UNVERIFIED_BANNER_RE.sub("", body_text).strip()
            banner_prefix = "> Note: [General Knowledge - live retrieval verified nahi]\n\n"

        chunks = _split_into_translation_chunks(body_text, per_sentence=True)
        deva_parts: List[str] = []
        hing_parts: List[str] = []

        for chunk in chunks:
            shielded, spans = _protect_technical_spans(chunk, protect_loanwords=True)
            if self.deva_backend is not None:
                msgs = [
                    {"role": "system", "content": "Translate the text below to Hindi."},
                    {"role": "user", "content": shielded},
                ]
                deva_chunk = self.deva_backend.chat(msgs, max_tokens=max(self.max_tokens, len(chunk) // 2 + 80), temperature=0.0)
            else:
                deva_chunk = self.fallback_fn(shielded, "hi")  # type: ignore[misc]
            deva_restored = _restore_technical_spans(deva_chunk, spans)
            deva_parts.append(deva_restored)
            hing_parts.append(deva_to_hinglish(deva_restored, source_en=chunk))

        deva_full = " ".join(deva_parts).strip()
        hing_full = " ".join(hing_parts).strip()
        hing_full = re.sub(r"\s{2,}", " ", hing_full)

        # Fallback: strip any residual Devanagari if unexpected symbol survived
        if DEVA_RE.search(hing_full):
            hing_full = DEVA_RE.sub("", hing_full).strip()

        # Numeric & citation integrity guard (never lose numbers or [1] citations during translation)
        expected_nums = NUMBER_TOKEN_RE.findall(english_text)
        missing_nums = [n for n in expected_nums if n.lower() not in hing_full.lower()]
        expected_cites = CITATION_RE.findall(english_text)
        missing_cites = [c for c in expected_cites if c not in hing_full]
        if missing_cites and hing_full:
            hing_full = f"{hing_full.rstrip('.')} {' '.join(missing_cites)}."
        if not hing_full:
            hing_full = body_text or english_text.strip()
        if banner_prefix:
            hing_full = f"{banner_prefix}{hing_full}"

        return TranslationResult(
            text=hing_full,
            detected_language=source_lang,
            translated=True,
            deva_intermediate=deva_full,
            missing_numbers=missing_nums,
        )
