"""
PROJECT NOVA - Resilient Live Web Search Engine (Sprint 4 Upgrade)
==================================================================
Uses Multi-Provider Abstraction (DuckDuckGo + Google News RSS Fallback).
Features:
- Automatic graceful fallback if primary search engine fails or is rate-limited
- Multi-query search support (for decomposed sub-queries)
- URL deduplication & UTM tracking parameter stripping
- 100% Free, zero paid API keys
"""

import logging
from typing import List, Optional

from config import settings
from retriever.models import SearchResult
from retriever.search_providers import (
    DuckDuckGoSearchProvider,
    GoogleNewsRSSSearchProvider,
    MultiProviderSearchManager,
    OpenMeteoWeatherProvider,
    WikipediaSearchProvider,
    is_fresh_or_news_query,
)

logger = logging.getLogger("nova.search")


class WebSearchEngine:
    """
    Resilient live search client for Project NOVA.
    Routes weather to Open-Meteo first, and cascades general web search:
    DuckDuckGo -> Wikipedia API -> Google News RSS.
    """

    def __init__(self, max_results: int = settings.MAX_SEARCH_RESULTS):
        self.max_results = max_results
        self.weather_provider = OpenMeteoWeatherProvider()
        self.manager = MultiProviderSearchManager(
            primary_provider=DuckDuckGoSearchProvider(),
            fallback_providers=[
                WikipediaSearchProvider(),
                GoogleNewsRSSSearchProvider(),
            ],
        )
        # Fresh/current/news queries fall back to Google News RSS BEFORE evergreen Wikipedia
        self.news_manager = MultiProviderSearchManager(
            primary_provider=DuckDuckGoSearchProvider(),
            fallback_providers=[
                GoogleNewsRSSSearchProvider(),
                WikipediaSearchProvider(),
            ],
        )

    def _pick_manager(self, query: str) -> MultiProviderSearchManager:
        return self.news_manager if is_fresh_or_news_query(query) else self.manager

    def search(self, query: str, max_results: Optional[int] = None) -> List[SearchResult]:
        """Executes search with automatic fallback across providers."""
        limit = max_results or self.max_results
        weather_res = self.weather_provider.search(query, limit=limit)
        if weather_res:
            return weather_res
        return self._pick_manager(query).search(query, limit=limit)

    def multi_search(self, queries: List[str], max_total_results: Optional[int] = None) -> List[SearchResult]:
        """Searches across multiple queries with URL deduplication and fallback."""
        max_total = max_total_results or self.max_results
        for q in queries:
            weather_res = self.weather_provider.search(q, limit=max_total)
            if weather_res:
                return weather_res
        mgr = self.news_manager if any(is_fresh_or_news_query(q) for q in queries) else self.manager
        return mgr.multi_search(queries, max_total_results=max_total)
