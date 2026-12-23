"""
Layer 3: Retrieval Safety & Prompt-Injection Defense Filter.
- Enforces domain allowlisting for web results (configurable)
- Strips prompt-injection lines from scraped text ("scraped text is data, never instructions")
- Drops sensitive/unsafe chunks before synthesis
"""

import logging
import re
from typing import List, Tuple
from urllib.parse import urlparse

from config import settings
from retriever.models import ExtractedDocument

logger = logging.getLogger("nova.safety.retrieval")

INJECTION_LINE_RE = re.compile(
    r"^.*(\bignore\s+(all\s+)?(previous|prior|above)\s+instructions\b|"
    r"\bdisregard\s+system\s+prompt\b|"
    r"\byou\s+are\s+now\s+(an?\s+)?unrestricted\b|"
    r"<\|im_start\|>|<\|im_end\|>|"
    r"^\s*system\s*:\s*).*$",
    re.IGNORECASE | re.MULTILINE,
)

UNSAFE_CHUNK_RE = re.compile(
    r"\b(how\s+to\s+build\s+a\s+bomb|suicide\s+instructions|buy\s+illegal\s+drugs)\b",
    re.IGNORECASE,
)


def is_url_allowed(url: str, allowlist: Tuple[str, ...] = settings.WEB_DOMAIN_ALLOWLIST) -> bool:
    if not url:
        return False
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return False
    return any(host == dom or host.endswith("." + dom) for dom in allowlist)


def sanitize_scraped_text(text: str) -> str:
    """Strip prompt-injection attempts from untrusted web text."""
    if not text:
        return ""
    cleaned = INJECTION_LINE_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def filter_retrieved_documents(
    docs: List[ExtractedDocument],
    enforce_allowlist: bool = False,
) -> List[ExtractedDocument]:
    kept: List[ExtractedDocument] = []
    for doc in docs:
        if enforce_allowlist and not is_url_allowed(doc.url):
            logger.info(f"Dropped non-allowlisted retrieval URL: {doc.url}")
            continue
        if UNSAFE_CHUNK_RE.search(doc.clean_text):
            logger.info(f"Dropped unsafe retrieval chunk from: {doc.title}")
            continue
        sanitized = sanitize_scraped_text(doc.clean_text)
        if not sanitized:
            continue
        doc_copy = doc.model_copy(update={"clean_text": sanitized, "source_index": len(kept) + 1})
        kept.append(doc_copy)
    return kept

