"""
PROJECT NOVA - Search Provider Abstraction & Fallback Engine (Sprint 4)
=======================================================================
Implements provider contracts and multi-provider resilience:
1. SearchProvider (Abstract Base Class)
2. DuckDuckGoSearchProvider (Primary live search)
3. GoogleNewsRSSSearchProvider (Resilient zero-key fallback provider)
4. MultiProviderSearchManager (Fallback orchestration, deduplication, fault tolerance)
"""

import html
import json
import logging
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from typing import List, Optional, Set
from urllib.parse import urlparse, urlunparse

from config import settings
from retriever.models import SearchResult

logger = logging.getLogger("nova.search.providers")


def clean_url(url: str) -> str:
    """Strips tracking queries (utm_*, fbclid, etc.) from candidate URLs."""
    try:
        parsed = urlparse(url)
        clean_query = re.sub(r"utm_[^&]+&?", "", parsed.query)
        clean_query = re.sub(r"fbclid=[^&]+&?", "", clean_query).rstrip("&?")
        return urlunparse((parsed.scheme, parsed.netloc, parsed.path, parsed.params, clean_query, ""))
    except Exception:
        return url


def is_junk_url(url: str) -> bool:
    """Filters out known spam registries, ad redirects, photo galleries, and translation loops."""
    junk_indicators = [
        "translate.google",
        "zaubacorp.com",
        "thecompanycheck.com",
        "sasasas.co.uk",
        "google.com/maps",
        "duckduckgo.com/go/",
        "upi.com/news_photos/",
        "/news_photos/",
        "/photo-gallery/",
        "/photos/",
        "login",
    ]
    lower = url.lower()
    return any(j in lower for j in junk_indicators)


class SearchProvider(ABC):
    """Abstract contract for search providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Name identifier of the provider."""
        pass

    @abstractmethod
    def search(self, query: str, limit: int = 5) -> List[SearchResult]:
        """Executes search and returns standardized SearchResult items."""
        pass


_FRESH_NEWS_RE = re.compile(
    r"\b(news|headlines?|current\s+affairs|breaking|today'?s?|yesterday'?s?|live\s+updates?|recent(?:ly)?|"
    r"latest|appointed|appointment|election|released|launched|update|"
    r"new\s+(?:head\s+)?(?:coach|captain|mentor|ceo|minister|president|manager|chairman|owner|signing|player)|"
    r"current\s+(?:head\s+)?(?:coach|captain|mentor|ceo|minister|president|manager|chairman)|"
    r"who\s+is\s+(?:the\s+)?(?:new|current))\b",
    re.IGNORECASE,
)


def is_fresh_or_news_query(query: str) -> bool:
    """Return True for queries needing recent news/live web results rather than evergreen Wikipedia pages."""
    return bool(_FRESH_NEWS_RE.search(query or ""))


def strip_search_filler(query: str) -> str:
    """Strip conversational question framing so DDG/News return crisp results instead of 'No results found'."""
    q = (query or "").strip()
    q = re.sub(
        r"^(?:can\s+you\s+(?:please\s+)?|could\s+you\s+(?:please\s+)?|please\s+)?(?:tell\s+me\s+(?:about\s+)?|who\s+(?:is|was|are)(?:\s+the)?|what\s+(?:is|was|are)(?:\s+the)?|give\s+me(?:\s+the)?)\s+",
        "",
        q,
        flags=re.IGNORECASE,
    )
    q = re.sub(r"[?!]+$", "", q).strip()
    return re.sub(r"\s+", " ", q) or (query or "").strip()


def is_headline_news_query(query: str) -> bool:
    """True only for general news/headlines roundups (NOT officeholder/entity lookups)."""
    return bool(
        re.search(
            r"\b(latest\s+news|news\s+(?:in|today|about|updates?)|headlines?|breaking\s+news|current\s+affairs|today'?s?\s+news|trending)\b",
            query or "",
            re.IGNORECASE,
        )
    )


def _score_search_hit(query: str, res: SearchResult) -> float:
    """Fast title+snippet relevance ranker so parallel DDG.text + DDG.news merge puts the BEST hit first."""
    q_low = (query or "").lower()
    stop = {
        "who", "what", "when", "where", "how", "why", "is", "was", "are", "were", "the", "a", "an",
        "of", "in", "on", "at", "to", "for", "and", "or", "tell", "me", "about", "please", "can", "you",
        "current", "new", "latest", "today", "todays", "now", "give", "find",
    }
    q_toks = [w for w in re.findall(r"[a-z0-9]{2,}", q_low) if w not in stop]
    t_low = (res.title or "").lower()
    s_low = (res.snippet or "").lower()
    u_low = (res.url or "").lower()
    # Skip photo-only titles
    if re.match(r"^\s*photo\s*:", t_low):
        return -100.0
    score = 0.0
    # Specific acronym expansions for sports/politics
    exp = {"csk": "chennai super kings", "rcb": "royal challengers", "pm": "prime minister", "cm": "chief minister", "usa": "united states", "us": "united states"}
    for tok in q_toks:
        alts = [tok] + ([exp[tok]] if tok in exp else [])
        if any(a in t_low for a in alts):
            score += 12.0
        elif any(a in s_low for a in alts):
            score += 6.0
        elif any(a in u_low for a in alts):
            score += 3.0
    # Strong role-phrase bonus/penalty so 'Prime Minister of Pakistan' beats 'Constitutional Court of Pakistan'
    role_phrases = (
        ("prime minister", ("prime minister", "pm ")),
        ("president", ("president",)),
        ("chief minister", ("chief minister",)),
        ("head coach", ("head coach", "coach")),
        ("coach", ("coach",)),
        ("ceo", ("ceo", "chief executive")),
        ("director", ("director", "directed by")),
        ("directed", ("directed by", "director")),
        ("price", ("price", "rate", "₹", "rs", "per gram")),
        ("rate", ("rate", "price", "₹", "rs", "per gram")),
        ("captain", ("captain", "skipper")),
    )
    for q_phrase, match_alts in role_phrases:
        if q_phrase in q_low:
            if any(a in t_low for a in match_alts):
                score += 20.0
            elif any(a in s_low for a in match_alts):
                score += 14.0
            else:
                score -= 22.0
            break
    # Authority bonus (Wikipedia, major sports/news outlets)
    if "en.wikipedia.org" in u_low and not is_fresh_or_news_query(query):
        score += 18.0
    elif any(k in u_low for k in ("en.wikipedia.org", "espncricinfo", "cricbuzz", "reuters", "apnews", "bbc.com", "ndtv", "livemint", "thehindu", "indianexpress", "hindustantimes", "sportingnews", "crictracker")):
        score += 6.0
    # Small recency boost for 2026 articles on current/new questions
    if is_fresh_or_news_query(query) and ("2026" in s_low or "2026" in t_low or "2026" in u_low):
        score += 5.0
    return score


class DuckDuckGoSearchProvider(SearchProvider):
    """Primary zero-key DuckDuckGo web search provider."""

    @property
    def provider_name(self) -> str:
        return "duckduckgo"

    @staticmethod
    def _collect_items(items: List[dict], results: List[SearchResult], limit: int, provider_name: str) -> None:
        for item in items:
            raw_url = item.get("url") or item.get("href") or item.get("link") or ""
            if raw_url.startswith("/"):
                raw_url = "https://duckduckgo.com" + raw_url
            norm_url = clean_url(raw_url)
            title = item.get("title") or "Web Result"
            snippet = item.get("body") or item.get("snippet") or ""
            pub_date = item.get("date") or ""
            if pub_date and pub_date[:10] not in snippet:
                snippet = f"[{pub_date[:10]}] {snippet}".strip()
            if norm_url and not is_junk_url(norm_url):
                if not any(r.url == norm_url for r in results):
                    results.append(
                        SearchResult(
                            source_index=len(results) + 1,
                            title=title,
                            url=norm_url,
                            snippet=snippet,
                            source=provider_name,
                        )
                    )
            if len(results) >= limit:
                break

    def search(self, query: str, limit: int = 5) -> List[SearchResult]:
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed

        try:
            try:
                from ddgs import DDGS
            except ImportError:
                from duckduckgo_search import DDGS

            search_q = strip_search_filler(query)
            # For general headline roundups use news-only; for everything else (including PM/CEO/coach/price/director/bio)
            # run BOTH DDG text and DDG news in parallel and merge-rank by true relevance + role match!
            modes = ("news",) if is_headline_news_query(query) else ("text", "news")

            def _run_ddg_mode(mode_name: str, q_str: str) -> List[dict]:
                with DDGS() as ddgs:
                    return list(
                        ddgs.news(q_str, max_results=max(limit, 4))
                        if mode_name == "news"
                        else ddgs.text(q_str, max_results=max(limit, 4))
                    )

            candidates: List[SearchResult] = []
            seen_urls: Set[str] = set()
            executor = ThreadPoolExecutor(max_workers=len(modes))
            futs = {executor.submit(_run_ddg_mode, m, search_q): m for m in modes}
            try:
                for fut in as_completed(futs, timeout=4.2):
                    mode = futs[fut]
                    try:
                        raw_items = fut.result(timeout=0.5)
                    except Exception as e:
                        logger.warning(f"DDG {mode} query error: {e}")
                        raw_items = []
                    batch: List[SearchResult] = []
                    self._collect_items(raw_items, batch, max(limit, 4), self.provider_name)
                    for item in batch:
                        if item.url not in seen_urls:
                            seen_urls.add(item.url)
                            candidates.append(item)
            except FuturesTimeoutError:
                logger.warning(f"DDG parallel query timed out at 4.2s for '{search_q}' (kept {len(candidates)} hits)")
            finally:
                executor.shutdown(wait=False, cancel_futures=True)

            # Rank merged results by query/role relevance so 'Shehbaz Sharif' beats 'Lavrov video'
            candidates.sort(key=lambda r: _score_search_hit(query, r), reverse=True)
            selected = candidates[:limit]
            for i, r in enumerate(selected, start=1):
                r.source_index = i
            return selected

        except Exception as e:
            logger.error(f"DuckDuckGo provider failed: {e}")
            raise


class GoogleNewsRSSSearchProvider(SearchProvider):
    """
    Fallback search provider using Google News RSS feeds.
    100% free, zero external keys, high uptime, native XML parsing.
    """

    @property
    def provider_name(self) -> str:
        return "google_news_rss"

    def search(self, query: str, limit: int = 5) -> List[SearchResult]:
        search_q = strip_search_filler(query)
        encoded_query = urllib.parse.quote_plus(search_q)
        rss_url = f"https://news.google.com/rss/search?q={encoded_query}&hl=en-IN&gl=IN&ceid=IN:en"

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            )
        }

        req = urllib.request.Request(rss_url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                xml_data = resp.read()

            root = ET.fromstring(xml_data)
            items = root.findall(".//item")
            results: List[SearchResult] = []

            for item in items[:limit]:
                title_elem = item.find("title")
                link_elem = item.find("link")
                desc_elem = item.find("description")
                pub_date_elem = item.find("pubDate")

                title = title_elem.text if title_elem is not None and title_elem.text else "News Article"
                link = link_elem.text if link_elem is not None and link_elem.text else ""
                raw_desc = desc_elem.text if desc_elem is not None and desc_elem.text else ""
                pub_date = pub_date_elem.text if pub_date_elem is not None else None

                # Clean HTML tags and entities from RSS description snippet
                clean_snippet = re.sub(r"<[^>]+>", " ", raw_desc)
                clean_snippet = html.unescape(clean_snippet)
                clean_snippet = re.sub(r"\s+", " ", clean_snippet).strip()

                norm_url = clean_url(link)
                if norm_url and not is_junk_url(norm_url):
                    if not any(r.url == norm_url for r in results):
                        results.append(
                            SearchResult(
                                source_index=len(results) + 1,
                                title=html.unescape(title),
                                url=norm_url,
                                snippet=clean_snippet,
                                source=self.provider_name,
                                published_at=pub_date,
                            )
                        )

            return results

        except Exception as e:
            logger.error(f"GoogleNewsRSS provider failed: {e}")
            return []


WMO_WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


class OpenMeteoWeatherProvider(SearchProvider):
    """Zero-key live weather provider powered by Open-Meteo (defaults to Panipat, Haryana near PIET)."""

    @property
    def provider_name(self) -> str:
        return "open_meteo"

    @staticmethod
    def _extract_location(query: str) -> str:
        q = re.sub(r"[?!.,]+", " ", query).strip()
        m = re.search(
            r"\b(?:weather|wheather|forecast|temperature|humidity)\s+(?:in|at|for|of)\s+([a-zA-Z\s]{2,40})",
            q,
            re.IGNORECASE,
        )
        if m:
            loc = re.sub(r"\b(today|now|tomorrow|please|current)\b", "", m.group(1), flags=re.IGNORECASE).strip()
            if loc:
                return loc
        m2 = re.search(
            r"\b([a-zA-Z]{3,30})\s+(?:weather|wheather|forecast|temperature)\b",
            q,
            re.IGNORECASE,
        )
        if m2 and m2.group(1).lower() not in {"today", "todays", "today's", "current", "live", "tell", "what", "the"}:
            return m2.group(1).strip()
        return "Panipat"

    def search(self, query: str, limit: int = 3) -> List[SearchResult]:
        if not re.search(r"\b(weather|wheather|forecast|temperature|humidity)\b", query, re.IGNORECASE):
            return []

        import requests

        location = self._extract_location(query)
        try:
            geo_resp = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": location, "count": 1, "language": "en", "format": "json"},
                timeout=5,
            )
            geo_resp.raise_for_status()
            geo_results = geo_resp.json().get("results") or []
            if not geo_results:
                # Fallback coordinates for Panipat / PIET Samalkha
                name, admin1, country, lat, lon = "Panipat", "Haryana", "India", 29.3909, 76.9635
            else:
                g = geo_results[0]
                name = g.get("name", location)
                admin1 = g.get("admin1", "")
                country = g.get("country", "")
                lat = g["latitude"]
                lon = g["longitude"]

            fc_url = (
                f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
                "&current=temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m,weather_code"
                "&daily=temperature_2m_max,temperature_2m_min&timezone=auto&forecast_days=1"
            )
            fc_resp = requests.get(fc_url, timeout=5)
            fc_resp.raise_for_status()
            data = fc_resp.json()
            curr = data.get("current", {})
            daily = data.get("daily", {})

            temp = curr.get("temperature_2m")
            feels = curr.get("apparent_temperature")
            humidity = curr.get("relative_humidity_2m")
            wind = curr.get("wind_speed_10m")
            code = int(curr.get("weather_code", 0) or 0)
            cond = WMO_WEATHER_CODES.get(code, "Clear to partly cloudy")
            obs_time = curr.get("time", "")
            date_str = obs_time.split("T")[0] if "T" in obs_time else obs_time

            tmax = (daily.get("temperature_2m_max") or [None])[0]
            tmin = (daily.get("temperature_2m_min") or [None])[0]
            loc_label = ", ".join(p for p in [name, admin1, country] if p)

            summary = (
                f"Live Weather Forecast for {loc_label} (date: {date_str}): "
                f"Current weather conditions in {name} are {cond} with a current temperature of {temp} °C "
                f"(feels like {feels} °C). Relative humidity is {humidity}% and wind speed is {wind} km/h. "
                f"Today's forecast temperature ranges between a low of {tmin} °C and a high of {tmax} °C according to live Open-Meteo meteorological observations."
            )
            return [
                SearchResult(
                    source_index=1,
                    title=f"Today's Weather in {loc_label}",
                    url=fc_url,
                    snippet=summary,
                    source=self.provider_name,
                    published_at=date_str or None,
                )
            ]
        except Exception as e:
            logger.warning(f"OpenMeteoWeatherProvider error: {e}")
            return []


class WikipediaSearchProvider(SearchProvider):
    """
    Encyclopedic search provider using Wikipedia Query Search + REST Summary API.
    100% free, zero external keys, authoritative for biographical, scientific, and general facts.
    """

    @property
    def provider_name(self) -> str:
        return "wikipedia"

    @staticmethod
    def _clean_search_terms(query: str) -> str:
        q = re.sub(
            r"^(who\s+(is|was|are|were)|what\s+(is|was|are|were)|where\s+(is|was)|when\s+(did|was)|tell\s+me\s+(about\s+)?|explain\s+)\s+",
            "",
            query.strip(),
            flags=re.IGNORECASE,
        )
        q = re.sub(r"[^\w\s\-\.]", " ", q).strip()
        q = re.sub(r"\bWikipedia\b", "", q, flags=re.IGNORECASE).strip()
        return re.sub(r"\s+", " ", q) or query.strip()

    def search(self, query: str, limit: int = 5) -> List[SearchResult]:
        clean_q = self._clean_search_terms(query)
        headers = {
            "User-Agent": "PIET-Jelly-CampusAssistant/1.0 (https://www.piet.co.in; local-rag)"
        }
        search_url = (
            "https://en.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={urllib.parse.quote_plus(clean_q)}&limit={limit}&srlimit={limit}&format=json"
        )
        req = urllib.request.Request(search_url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            hits = data.get("query", {}).get("search", [])
            q_core_toks = [
                w for w in re.findall(r"[a-z0-9]{2,}", clean_q.lower())
                if w not in {"the", "and", "for", "new", "who", "what", "how", "why", "head", "of", "in", "on", "to"}
            ]
            results: List[SearchResult] = []
            for hit in hits[:limit]:
                title = hit.get("title", "").strip()
                if not title:
                    continue
                raw_snip = re.sub(r"<[^>]+>", " ", hit.get("snippet", ""))
                snippet = re.sub(r"\s+", " ", html.unescape(raw_snip)).strip()
                # Reject completely off-topic Wikipedia hits (e.g. basketball coach on CSK cricket query)
                if q_core_toks:
                    t_low = title.lower()
                    s_low = snippet.lower()
                    title_hits = sum(1 for tok in q_core_toks if tok in t_low)
                    body_hits = sum(1 for tok in q_core_toks if tok in s_low)
                    if title_hits == 0 and body_hits < min(2, len(q_core_toks)):
                        continue
                slug = urllib.parse.quote(title.replace(" ", "_"))
                page_url = f"https://en.wikipedia.org/wiki/{slug}"

                # Fetch concise REST summary for top hit so even short responses are rich
                if not results:
                    try:
                        sum_req = urllib.request.Request(
                            f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
                            headers=headers,
                        )
                        with urllib.request.urlopen(sum_req, timeout=4.0) as sresp:
                            sdata = json.loads(sresp.read().decode("utf-8"))
                        extract = (sdata.get("extract") or "").strip()
                        if len(extract) > len(snippet):
                            snippet = extract
                    except Exception:
                        pass

                results.append(
                    SearchResult(
                        source_index=len(results) + 1,
                        title=f"{title} - Wikipedia",
                        url=page_url,
                        snippet=snippet,
                        source=self.provider_name,
                        published_at=None,
                    )
                )
            return results
        except Exception as e:
            logger.error(f"WikipediaSearchProvider failed: {e}")
            return []


class MultiProviderSearchManager:
    """
    Coordinates primary search with automatic graceful fallback.
    Prevents single point of failure (e.g. DDG rate limit or block).
    Cascades: DuckDuckGo -> GoogleNewsRSS -> Wikipedia
    """

    def __init__(
        self,
        primary_provider: Optional[SearchProvider] = None,
        fallback_providers: Optional[List[SearchProvider]] = None,
    ):
        self.primary = primary_provider or DuckDuckGoSearchProvider()
        self.fallbacks = fallback_providers or [
            GoogleNewsRSSSearchProvider(),
            WikipediaSearchProvider(),
        ]

    def search(self, query: str, limit: int = 5) -> List[SearchResult]:
        """
        Attempts primary provider first. If it raises an exception or returns
        zero results, cascades to fallback providers.
        """
        # 1. Try Primary Provider
        try:
            primary_results = self.primary.search(query, limit=limit)
            if primary_results:
                return primary_results
            logger.info(f"Primary provider '{self.primary.provider_name}' returned 0 results. Triggering fallback.")
        except Exception as e:
            logger.warning(f"Primary provider '{self.primary.provider_name}' error: {e}. Triggering fallback.")

        # 2. Try Fallback Providers
        for fb in self.fallbacks:
            try:
                fb_results = fb.search(query, limit=limit)
                if fb_results:
                    logger.info(f"Fallback provider '{fb.provider_name}' successfully retrieved {len(fb_results)} results.")
                    return fb_results
            except Exception as e:
                logger.warning(f"Fallback provider '{fb.provider_name}' error: {e}")

        return []

    def multi_search(self, queries: List[str], max_total_results: int = 5, total_timeout_s: float = 8.0) -> List[SearchResult]:
        """
        Searches across multiple queries with URL deduplication, domain authority ranking,
        contiguous indexing, and a strict wall-clock budget so slow providers never stall chat.
        """
        import time as _time

        seen_urls: Set[str] = set()
        candidates: List[SearchResult] = []
        t0 = _time.monotonic()

        per_query_limit = max(2, (max_total_results // max(len(queries), 1)) + 1)
        for q in queries:
            if candidates and (_time.monotonic() - t0) >= total_timeout_s:
                logger.info(f"multi_search time budget ({total_timeout_s:.1f}s) reached with {len(candidates)} candidate(s).")
                break
            results = self.search(q, limit=per_query_limit)
            for r in results:
                if r.url not in seen_urls:
                    seen_urls.add(r.url)
                    candidates.append(r)
            if len(candidates) >= max_total_results and (_time.monotonic() - t0) >= 2.0:
                break

        # Domain authority weighting
        authoritative_keys = [
            "wikipedia.org", "espncricinfo.com", "cricinfo.com", "bbc.com",
            "reuters.com", "thehindu.com", "indianexpress.com", "ndtv.com", "apple.com"
        ]

        def rank_key(res: SearchResult) -> int:
            url_lower = res.url.lower()
            for rank, key in enumerate(authoritative_keys):
                if key in url_lower:
                    return rank
            return 99

        candidates.sort(key=rank_key)
        selected = candidates[:max_total_results]

        # Re-index 1-based
        for i, item in enumerate(selected, start=1):
            item.source_index = i

        return selected


def fetch_wikipedia_summary(query: str, timeout: float = 3.0):
    """Fetch canonical Wikipedia intro extract via MediaWiki Action API for 'who is/was <public figure>' queries."""
    from retriever.models import ExtractedDocument

    clean_q = re.sub(
        r"^(?:can\s+you\s+tell\s+me\s+|please\s+)?(?:who\s+(?:is|was|are)|what\s+(?:is|was|are)|tell\s+me\s+about|biography\s+of|explain|define|history\s+of)\s+",
        "",
        (query or "").strip(),
        flags=re.IGNORECASE,
    )
    clean_q = re.sub(r"\b(?:career|life|achievements?|biography|legacy|records?|history)\b", "", clean_q, flags=re.IGNORECASE)
    clean_q = re.sub(r"[?!.,]+$", "", clean_q).strip()
    if len(clean_q) < 2:
        return None
    # Wikimedia requires a descriptive custom User-Agent; default browser/generic UAs get HTTP 429 on REST endpoints.
    headers = {"User-Agent": "PIET-Jelly-CampusAssistant/1.0 (https://www.piet.co.in; local-rag)"}
    try:
        search_url = (
            "https://en.wikipedia.org/w/api.php?action=query&list=search&srlimit=3&srinfo=suggestion&format=json&srsearch="
            + urllib.parse.quote(clean_q)
        )
        req = urllib.request.Request(search_url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        qblock = data.get("query") or {}
        candidates = [item.get("title", "") for item in (qblock.get("search") or []) if item.get("title")]
        sugg = (qblock.get("searchinfo") or {}).get("suggestion")
        if not candidates and sugg:
            candidates = [sugg]
        if not candidates:
            return None

        for title in candidates[:2]:
            ext_url = (
                "https://en.wikipedia.org/w/api.php?action=query&prop=extracts|info&exintro=1&explaintext=1"
                "&inprop=url&redirects=1&format=json&titles="
                + urllib.parse.quote(title)
            )
            req_e = urllib.request.Request(ext_url, headers=headers)
            with urllib.request.urlopen(req_e, timeout=timeout) as resp_e:
                edata = json.loads(resp_e.read().decode("utf-8", errors="ignore"))
            pages = (edata.get("query") or {}).get("pages") or {}
            page = next(iter(pages.values()), {}) if isinstance(pages, dict) else {}
            extract = (page.get("extract") or "").strip()
            if len(extract) < 60:
                continue
            resolved_title = page.get("title") or title
            slug = urllib.parse.quote(resolved_title.replace(" ", "_"), safe="")
            page_url = page.get("fullurl") or f"https://en.wikipedia.org/wiki/{slug}"
            ts = (page.get("touched") or "")[:10] or "undated"
            return ExtractedDocument(
                source_index=1,
                title=f"{resolved_title} - Wikipedia",
                url=page_url,
                clean_text=extract,
                published_date=ts,
                word_count=len(extract.split()),
                is_success=True,
            )
    except Exception as e:
        logger.debug(f"Wikipedia summary lookup skipped: {e}")
    return None


