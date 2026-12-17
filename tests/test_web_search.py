"""Tests for Tavily web search, query routing, and independent image retrieval."""

from __future__ import annotations

from config.settings import settings
from services.image_search import ImageSearchService, build_image_search_query
from services.query_router import QueryRouter, RouteMode
from services.tavily_search import TavilySearchService


def test_query_router_modes_and_web_toggle() -> None:
    router = QueryRouter()

    # Document RAG only
    d1 = router.route(
        "Explain the architecture described in my uploaded PDF.",
        has_documents=True,
        web_search_enabled=True,
    )
    assert d1.mode == RouteMode.DOCUMENT_RAG
    assert d1.use_documents and not d1.use_web_search

    # Web search only
    d2 = router.route(
        "What are the latest developments in AI agents?",
        has_documents=True,
        web_search_enabled=True,
    )
    assert d2.mode == RouteMode.WEB_SEARCH
    assert d2.use_web_search and not d2.use_documents

    # Hybrid PDF + Web
    d3 = router.route(
        "Compare the technology in my PDF with the latest industry developments.",
        has_documents=True,
        web_search_enabled=True,
    )
    assert d3.mode == RouteMode.HYBRID
    assert d3.use_documents and d3.use_web_search

    # Direct URL extraction
    d4 = router.route(
        "Read this article and summarize it: https://example.com/post",
        has_documents=True,
        web_search_enabled=True,
    )
    assert d4.mode == RouteMode.URL_EXTRACT
    assert d4.use_url_extract and d4.urls == ["https://example.com/post"]

    # Manual disable web search toggle respected
    d5 = router.route(
        "What are the latest developments in AI agents?",
        has_documents=False,
        web_search_enabled=False,
    )
    assert d5.web_blocked_by_toggle is True
    assert d5.use_web_search is False


def test_tavily_missing_key_handled_gracefully() -> None:
    svc = TavilySearchService(api_key="")
    resp = svc.search("AI agents")
    assert not resp.success
    assert "TAVILY_API_KEY" in resp.error


def test_image_query_builder_and_broken_url_rejection() -> None:
    q = build_image_search_query("Explain the architecture of James Webb Space Telescope")
    assert "James" in q and "Webb" in q and "Explain" not in q

    img_svc = ImageSearchService(tavily_api_key="")
    valid, w, h = img_svc._verify_image_url("http://127.0.0.1/image.png")
    assert not valid and w == 0 and h == 0

    valid2, _, _ = img_svc._verify_image_url("https://nonexistent.invalid/broken.jpg")
    assert not valid2


def test_live_tavily_and_image_search_if_network_available() -> None:
    if not settings.tavily_api_key:
        return
    tavily = TavilySearchService()
    resp = tavily.search("Retrieval-Augmented Generation", max_results=3, enrich_top_pages=False)
    assert resp.success, f"Tavily search failed: {resp.error}"
    assert len(resp.results) >= 1
    assert resp.results[0].url.startswith("http")

    img_svc = ImageSearchService()
    img = img_svc.find_primary_image("Albert Einstein physicist")
    assert img is not None
    assert img.url.startswith("http")
    assert img.attribution
    assert img.source_url
