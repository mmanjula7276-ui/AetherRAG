"""Dedicated Tavily live web search service with ranking, enrichment, and caching."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import requests

from config.settings import settings
from services.website_extractor import WebsiteExtractor

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


@dataclass
class WebSearchResult:
    """Single web search result returned by Tavily."""

    title: str
    url: str
    content: str
    score: float = 0.0
    published_date: str = ""
    extracted_full_text: str = ""

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "url": self.url,
            "content": self.content,
            "score": round(float(self.score), 4),
            "published_date": self.published_date,
            "extracted_full_text": self.extracted_full_text,
        }


@dataclass
class WebSearchResponse:
    """Structured response from Tavily web search."""

    query: str
    results: List[WebSearchResult] = field(default_factory=list)
    success: bool = True
    error: str = ""
    cached: bool = False


class TavilySearchService:
    """Executes real live internet searches via the Tavily Search API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        timeout: Optional[int] = None,
        cache_ttl: Optional[int] = None,
        extractor: Optional[WebsiteExtractor] = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else settings.tavily_api_key).strip()
        self.timeout = timeout or settings.request_timeout
        self.cache_ttl = cache_ttl or settings.cache_ttl_seconds
        self.extractor = extractor or WebsiteExtractor()
        self._cache: Dict[Tuple[str, int, str], Tuple[float, WebSearchResponse]] = {}

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def search(
        self,
        query: str,
        max_results: Optional[int] = None,
        search_depth: str = "basic",
        enrich_top_pages: bool = True,
    ) -> WebSearchResponse:
        """Search the web via Tavily, rank results by relevance, and optionally enrich top URLs."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return WebSearchResponse(
                query=cleaned_query,
                success=False,
                error="Search query cannot be empty.",
            )

        if not self.api_key:
            return WebSearchResponse(
                query=cleaned_query,
                success=False,
                error="Tavily API key is not configured. Set TAVILY_API_KEY in your .env file.",
            )

        k = max(1, min(max_results or settings.max_search_results, 10))
        cache_key = (cleaned_query.lower(), k, search_depth)
        now = time.time()
        cached = self._cache.get(cache_key)
        if cached and (now - cached[0]) < self.cache_ttl:
            resp = cached[1]
            return WebSearchResponse(
                query=resp.query,
                results=resp.results,
                success=resp.success,
                error=resp.error,
                cached=True,
            )

        payload = {
            "api_key": self.api_key,
            "query": cleaned_query,
            "max_results": k,
            "search_depth": search_depth,
            "include_answer": False,
            "include_raw_content": False,
            "include_images": False,
        }

        try:
            response = requests.post(
                TAVILY_SEARCH_URL,
                json=payload,
                timeout=self.timeout,
            )
        except requests.Timeout:
            return WebSearchResponse(
                query=cleaned_query,
                success=False,
                error=f"Tavily search timed out after {self.timeout}s.",
            )
        except requests.RequestException as exc:
            return WebSearchResponse(
                query=cleaned_query,
                success=False,
                error=f"Network error contacting Tavily API: {exc}",
            )

        if response.status_code == 401:
            return WebSearchResponse(
                query=cleaned_query,
                success=False,
                error="Tavily API authentication failed (HTTP 401). Check TAVILY_API_KEY.",
            )
        if response.status_code == 429:
            return WebSearchResponse(
                query=cleaned_query,
                success=False,
                error="Tavily API rate limit exceeded (HTTP 429). Please wait and retry.",
            )
        if response.status_code >= 400:
            detail = ""
            try:
                detail = response.json().get("detail", "") or response.text[:200]
            except Exception:
                detail = response.text[:200]
            return WebSearchResponse(
                query=cleaned_query,
                success=False,
                error=f"Tavily API error (HTTP {response.status_code}): {detail}",
            )

        try:
            data = response.json()
        except ValueError:
            return WebSearchResponse(
                query=cleaned_query,
                success=False,
                error="Tavily API returned invalid JSON.",
            )

        raw_results = data.get("results", []) or []
        parsed: List[WebSearchResult] = []
        for item in raw_results:
            url = (item.get("url") or "").strip()
            if not url:
                continue
            parsed.append(
                WebSearchResult(
                    title=(item.get("title") or url).strip(),
                    url=url,
                    content=(item.get("content") or "").strip(),
                    score=float(item.get("score") or 0.0),
                    published_date=(item.get("published_date") or "").strip(),
                )
            )

        parsed.sort(key=lambda r: r.score, reverse=True)

        if not parsed:
            return WebSearchResponse(
                query=cleaned_query,
                results=[],
                success=True,
                error="",
            )

        # Enrich top results with full extracted content when snippets are brief
        if enrich_top_pages:
            enriched_count = 0
            for item in parsed:
                if enriched_count >= 2:
                    break
                if len(item.content) < 600:
                    page = self.extractor.extract(item.url, allow_playwright_fallback=False)
                    if page.success and page.text:
                        item.extracted_full_text = page.text[:4000]
                        enriched_count += 1

        result_obj = WebSearchResponse(
            query=cleaned_query,
            results=parsed,
            success=True,
        )
        self._cache[cache_key] = (now, result_obj)
        return result_obj
