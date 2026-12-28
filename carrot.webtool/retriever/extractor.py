"""
PROJECT NOVA - High-Fidelity Web Content Extractor
==================================================
Extracts clean, readable Markdown/text from web pages using Trafilatura.
Features:
- Strips ads, navigation bars, cookie banners, footer links, and CSS boilerplate
- Concurrent multi-threaded page extraction for ultra-low latency (~1s for 4 URLs)
- Automatic BeautifulSoup fallback if Trafilatura returns empty text
- Search snippet fallback if website blocks scraping or times out
"""

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional
from bs4 import BeautifulSoup
import requests
from requests.adapters import HTTPAdapter
import trafilatura
from trafilatura.settings import use_config

from config import settings
from retriever.models import ExtractedDocument, SearchResult

logger = logging.getLogger("nova.extractor")

# Configure Trafilatura strict per-URL timeout (3s)
PER_URL_TIMEOUT = min(max(int(getattr(settings, "SEARCH_TIMEOUT_SECONDS", 4)), 3), 4)
traf_config = use_config()
traf_config.set("DEFAULT", "DOWNLOAD_TIMEOUT", str(min(PER_URL_TIMEOUT, 3)))


def _make_fast_session() -> requests.Session:
    sess = requests.Session()
    adapter = HTTPAdapter(max_retries=0)
    sess.mount("http://", adapter)
    sess.mount("https://", adapter)
    return sess


class WebContentExtractor:
    """
    Fetches and cleans web pages into high-density, noise-free text.
    Preserves full article text for paragraph-aware semantic chunking.
    """

    def __init__(self, max_chars_per_page: int = 25000):
        self.max_chars_per_page = max_chars_per_page

    def extract_single(self, search_item: SearchResult) -> ExtractedDocument:
        """
        Fetches and cleans a single URL.
        Falls back to search snippet if the web page is paywalled or unreachable.
        """
        url = search_item.url
        logger.info(f"Extracting content from [{search_item.source_index}]: {url}")

        try:
            # -1. Structured API search results (e.g., Open-Meteo live weather JSON summary)
            if "api.open-meteo.com" in url and search_item.snippet and len(search_item.snippet.strip()) >= 30:
                return ExtractedDocument(
                    source_index=search_item.source_index,
                    title=search_item.title,
                    url=url,
                    clean_text=search_item.snippet.strip(),
                    published_date=getattr(search_item, "published_at", None),
                    word_count=len(search_item.snippet.split()),
                    is_success=True,
                )

            # -0.5. Google News RSS wrapper URLs are JS redirects — keep rich title/snippet immediately (0ms)
            if "news.google.com/rss/articles/" in url:
                combined_rss = (search_item.snippet or "").strip()
                if len(combined_rss) < len(search_item.title or ""):
                    combined_rss = f"{search_item.title}. {combined_rss}".strip()
                return ExtractedDocument(
                    source_index=search_item.source_index,
                    title=search_item.title,
                    url=url,
                    clean_text=combined_rss,
                    published_date=getattr(search_item, "published_at", None),
                    word_count=len(combined_rss.split()),
                    is_success=True,
                )

            # -0.25. Wikipedia articles -> MediaWiki Action API plain-text intro (no infobox table junk, no 403!)
            if "en.wikipedia.org/wiki/" in url:
                import json as _json
                import urllib.parse as _up
                import urllib.request as _ur
                try:
                    slug = url.split("/wiki/", 1)[1].split("#", 1)[0].split("?", 1)[0]
                    title_param = _up.unquote(slug).replace("_", " ")
                    api_url = (
                        "https://en.wikipedia.org/w/api.php?action=query&prop=extracts|info"
                        "&exintro=1&explaintext=1&inprop=url&redirects=1&format=json&titles="
                        + _up.quote(title_param)
                    )
                    wreq = _ur.Request(api_url, headers={"User-Agent": "PIET-Jelly-CampusAssistant/1.0 (https://www.piet.co.in; local-rag)"})
                    with _ur.urlopen(wreq, timeout=5.0) as wresp:
                        wdata = _json.loads(wresp.read().decode("utf-8", errors="ignore"))
                    pages = (wdata.get("query") or {}).get("pages") or {}
                    page = next(iter(pages.values()), {}) if isinstance(pages, dict) else {}
                    extract = re.sub(r"[ \t]{2,}", " ", (page.get("extract") or "").strip())
                    if len(extract) >= 60:
                        if len(extract) > self.max_chars_per_page:
                            extract = extract[: self.max_chars_per_page].rsplit(" ", 1)[0]
                        return ExtractedDocument(
                            source_index=search_item.source_index,
                            title=f"{page.get('title') or search_item.title}",
                            url=page.get("fullurl") or url,
                            clean_text=extract,
                            published_date=getattr(search_item, "published_at", None),
                            word_count=len(extract.split()),
                            is_success=True,
                        )
                except Exception:
                    pass

            # 0. If DuckDuckGo redirect URL, resolve to final real destination URL fast (no retries)
            fast_sess = _make_fast_session()
            if "duckduckgo.com/go/v1" in url:
                try:
                    head_res = fast_sess.get(
                        url, allow_redirects=True, timeout=(2.0, float(PER_URL_TIMEOUT)), headers={"User-Agent": settings.USER_AGENT}
                    )
                    if head_res and head_res.url:
                        url = head_res.url
                except Exception:
                    pass

            # 1. Fetch raw HTML with strict connect/read timeout (fail-fast on unreachable hosts, 0 retries)
            downloaded = None
            clean_text = None
            try:
                resp = fast_sess.get(
                    url,
                    allow_redirects=True,
                    timeout=(2.0, float(PER_URL_TIMEOUT)),
                    headers={"User-Agent": settings.USER_AGENT},
                )
                if resp.status_code == 200 and resp.content:
                    try:
                        downloaded = resp.content.decode("utf-8")
                    except UnicodeDecodeError:
                        resp.encoding = resp.apparent_encoding or "utf-8"
                        downloaded = resp.text
            except requests.exceptions.RequestException:
                # Immediately skip Jina fallback if host is unreachable/refused; retain snippet fast
                return ExtractedDocument(
                    source_index=search_item.source_index,
                    title=search_item.title,
                    url=url,
                    clean_text=search_item.snippet,
                    word_count=len(search_item.snippet.split()),
                    is_success=False,
                    error_message="Host unreachable or timed out within per-URL budget. Search snippet retained.",
                )

            # 1B. Optional Jina Reader only on HTTP block (401/403/429) when not running on low-power edge CPU
            if not downloaded and getattr(settings, "LLM_BACKEND", "") != "llama_cpp":
                try:
                    jina_res = fast_sess.get(
                        f"https://r.jina.ai/{url}",
                        headers={"User-Agent": settings.USER_AGENT},
                        timeout=(1.5, 2.5),
                    )
                    if jina_res.status_code == 200 and len(jina_res.text.strip()) > 100:
                        clean_text = jina_res.text.strip()
                except Exception:
                    pass

            if not downloaded and not clean_text:
                logger.warning(f"Failed to download URL: {url}. Using search snippet fallback.")
                return ExtractedDocument(
                    source_index=search_item.source_index,
                    title=search_item.title,
                    url=url,
                    clean_text=search_item.snippet,
                    word_count=len(search_item.snippet.split()),
                    is_success=False,
                    error_message="Page could not be fetched (timeout or blocked). Search snippet retained.",
                )

            # 2. Extract clean article text & remove boilerplate if not already rescued by Jina
            if not clean_text and downloaded:
                clean_text = trafilatura.extract(
                    downloaded,
                    include_links=False,
                    include_images=False,
                    include_tables=True,
                    output_format="txt",
                    config=traf_config,
                )

            # 3. Fallback to BeautifulSoup if Trafilatura returned nothing
            if (not clean_text or len(clean_text.strip()) < 50) and downloaded:
                logger.debug(f"Trafilatura returned sparse text for {url}. Attempting BeautifulSoup fallback.")
                soup = BeautifulSoup(downloaded, "html.parser")
                # Remove script, style, header, footer, nav tags
                for element in soup(["script", "style", "nav", "footer", "header", "noscript"]):
                    element.decompose()
                clean_text = " ".join(soup.stripped_strings)

            # 4. If still empty or only JS wrapper boilerplate (e.g., Google News), fall back to the search snippet
            if not clean_text or len(clean_text.strip()) < 30 or clean_text.strip().lower() in {"google news", "loading..."}:
                clean_text = search_item.snippet

            # If snippet itself is richer than ultra-short extracted text (e.g. weather API summary or RSS snippet)
            if search_item.snippet and len(search_item.snippet.strip()) > len((clean_text or "").strip()) and len((clean_text or "").split()) < 25:
                clean_text = search_item.snippet

            # 5. Extract metadata (Date, Author) only when raw HTML was downloaded
            metadata = None
            if downloaded:
                try:
                    metadata = trafilatura.extract_metadata(downloaded)
                except Exception:
                    metadata = None
            pub_date = (metadata.date if metadata else None) or getattr(search_item, "published_at", None)
            author = metadata.author if metadata else None

            # 6. Truncate long pages to avoid filling the context window with fluff
            if len(clean_text) > self.max_chars_per_page:
                clean_text = clean_text[:self.max_chars_per_page].rsplit(" ", 1)[0] + " ... [Truncated]"

            words = len(clean_text.split())

            return ExtractedDocument(
                source_index=search_item.source_index,
                title=search_item.title,
                url=url,
                clean_text=clean_text.strip(),
                published_date=pub_date,
                author=author,
                word_count=words,
                is_success=True,
            )

        except Exception as e:
            logger.error(f"Error extracting from {url}: {e}")
            # Fall back to search snippet so we never lose evidence completely
            return ExtractedDocument(
                source_index=search_item.source_index,
                title=search_item.title,
                url=url,
                clean_text=search_item.snippet,
                word_count=len(search_item.snippet.split()),
                is_success=False,
                error_message=f"Extraction error: {str(e)}",
            )

    def extract_batch(self, search_results: List[SearchResult], total_budget_seconds: Optional[float] = None) -> List[ExtractedDocument]:
        """
        Extracts content from multiple search results in parallel within a strict total time budget (~6s).
        Any pending or unreachable URLs fall back to their snippets without blocking.
        """
        if not search_results:
            return []

        default_budget = 5.5 if getattr(settings, "LLM_BACKEND", "") == "llama_cpp" else float(getattr(settings, "WEB_TOTAL_BUDGET_SECONDS", 6.0))
        budget = float(total_budget_seconds or default_budget)
        logger.info(f"Extracting {len(search_results)} web pages in parallel (budget={budget:.1f}s)...")
        docs_by_idx = {}
        by_future = {}

        executor = ThreadPoolExecutor(max_workers=min(len(search_results), 5))
        try:
            for item in search_results:
                fut = executor.submit(self.extract_single, item)
                by_future[fut] = item
            try:
                for future in as_completed(by_future, timeout=budget):
                    item = by_future[future]
                    try:
                        docs_by_idx[item.source_index] = future.result(timeout=0.5)
                    except Exception as e:
                        logger.error(f"Thread execution error during extraction: {e}")
            except Exception:
                logger.warning(f"Web extraction total budget ({budget:.1f}s) reached; falling back to snippets for remaining URLs.")
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        # Backfill any timed-out URLs cleanly with search snippets
        for item in search_results:
            if item.source_index not in docs_by_idx:
                docs_by_idx[item.source_index] = ExtractedDocument(
                    source_index=item.source_index,
                    title=item.title,
                    url=item.url,
                    clean_text=item.snippet,
                    word_count=len(item.snippet.split()),
                    is_success=False,
                    error_message=f"Exceeded total web extraction budget ({budget:.1f}s). Search snippet retained.",
                )

        from retriever.news_db_retriever import clean_mojibake
        docs = list(docs_by_idx.values())
        for d in docs:
            if d.clean_text:
                d.clean_text = clean_mojibake(d.clean_text)
            if d.title:
                d.title = clean_mojibake(d.title)
        docs.sort(key=lambda d: d.source_index)
        return docs

