"""Intelligent query routing between Document RAG, Web Search, URL Extraction, and Hybrid."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

URL_REGEX = re.compile(r"https?://[^\s<>\"'\]\)]+", re.IGNORECASE)

DOCUMENT_KEYWORDS = (
    "pdf", "document", "documents", "uploaded", "paper", "report", "file",
    "files", "manuscript", "whitepaper", "manual", "section", "chapter",
    "page ", "pages", "according to the text", "in my ", "from my ",
    "architecture described", "methodology described", "in the doc",
)

WEB_RECENCY_KEYWORDS = (
    "latest", "recent", "newest", "current", "currently", "today",
    "this week", "this month", "this year", "2025", "2026", "news",
    "trending", "industry", "state of the art", "state-of-the-art",
    "live", "online", "internet", "web", "market", "release", "announced",
    "developments", "breakthroughs", "updates",
)

HYBRID_COMPARISON_KEYWORDS = (
    "compare", "comparison", "versus", " vs ", "contrast", "align with",
    "differ from", "difference between", "how does this stack up",
    "benchmark against", "alongside", "with the latest", "with current",
)


class RouteMode(str, Enum):
    """Supported execution routes."""

    DOCUMENT_RAG = "document_rag"
    WEB_SEARCH = "web_search"
    URL_EXTRACT = "url_extract"
    HYBRID = "hybrid"


@dataclass
class RouteDecision:
    """Routing plan produced by QueryRouter."""

    mode: RouteMode
    reason: str
    urls: List[str] = field(default_factory=list)
    use_documents: bool = False
    use_web_search: bool = False
    use_url_extract: bool = False
    web_blocked_by_toggle: bool = False


class QueryRouter:
    """Determines the optimal retrieval pipeline without unnecessary web calls."""

    @staticmethod
    def extract_urls(text: str, explicit_url: str = "") -> List[str]:
        """Extract unique URLs from the prompt and optional dedicated URL field."""
        found: List[str] = []
        if explicit_url and explicit_url.strip():
            raw = explicit_url.strip()
            if not raw.startswith(("http://", "https://")) and "." in raw:
                raw = f"https://{raw}"
            found.append(raw)
        for match in URL_REGEX.findall(text or ""):
            cleaned = match.rstrip(".,;:!?)")
            if cleaned not in found:
                found.append(cleaned)
        return found

    def route(
        self,
        query: str,
        has_documents: bool,
        web_search_enabled: bool = True,
        explicit_url: str = "",
        previous_mode: Optional[str] = None,
        doc_probe_score: float = 0.0,
    ) -> RouteDecision:
        """Route user query to Document RAG, Web Search, URL Extraction, or Hybrid."""
        lowered = f" {(query or '').lower()} "
        urls = self.extract_urls(query, explicit_url)

        mentions_doc = any(kw in lowered for kw in DOCUMENT_KEYWORDS)
        mentions_recency = any(kw in lowered for kw in WEB_RECENCY_KEYWORDS)
        mentions_compare = any(kw in lowered for kw in HYBRID_COMPARISON_KEYWORDS)

        # 1. Explicit URL provided
        if urls:
            if has_documents and (mentions_doc or mentions_compare):
                return RouteDecision(
                    mode=RouteMode.HYBRID,
                    reason="Combining extracted URL content with uploaded PDF context.",
                    urls=urls,
                    use_documents=True,
                    use_web_search=False,
                    use_url_extract=True,
                )
            return RouteDecision(
                mode=RouteMode.URL_EXTRACT,
                reason="Direct website URL detected; extracting and analyzing page content.",
                urls=urls,
                use_documents=False,
                use_web_search=False,
                use_url_extract=True,
            )

        # 2. Combined PDF + Web comparison / external validation
        if has_documents and (
            (mentions_doc and (mentions_recency or mentions_compare))
            or (mentions_compare and mentions_recency)
        ):
            if web_search_enabled:
                return RouteDecision(
                    mode=RouteMode.HYBRID,
                    reason="Query compares or augments uploaded PDF knowledge with current web information.",
                    use_documents=True,
                    use_web_search=True,
                )
            return RouteDecision(
                mode=RouteMode.DOCUMENT_RAG,
                reason="Web search is disabled; answering using uploaded PDF context only.",
                use_documents=True,
                use_web_search=False,
                web_blocked_by_toggle=True,
            )

        # 3. Document-focused queries when PDFs exist
        if has_documents and mentions_doc and not mentions_recency:
            return RouteDecision(
                mode=RouteMode.DOCUMENT_RAG,
                reason="Query refers to uploaded PDF documents.",
                use_documents=True,
                use_web_search=False,
            )

        # 4. Live web queries
        if mentions_recency and not mentions_doc:
            if web_search_enabled:
                return RouteDecision(
                    mode=RouteMode.WEB_SEARCH,
                    reason="Query asks for current or live web information.",
                    use_documents=False,
                    use_web_search=True,
                )
            return RouteDecision(
                mode=RouteMode.DOCUMENT_RAG if has_documents else RouteMode.WEB_SEARCH,
                reason="Live web search is disabled by user toggle.",
                use_documents=has_documents,
                use_web_search=False,
                web_blocked_by_toggle=True,
            )

        # 5. Ambiguous query: check if PDFs are indexed and semantically relevant or follow-up
        if has_documents:
            # High semantic overlap with uploaded PDFs -> stay local, don't waste web search
            if doc_probe_score >= 0.32 or (
                previous_mode == RouteMode.DOCUMENT_RAG.value and len(lowered.split()) <= 12
            ):
                return RouteDecision(
                    mode=RouteMode.DOCUMENT_RAG,
                    reason="Relevant context found in uploaded PDF documents.",
                    use_documents=True,
                    use_web_search=False,
                )

            # Moderate/low PDF overlap and web search is enabled
            if not web_search_enabled:
                return RouteDecision(
                    mode=RouteMode.DOCUMENT_RAG,
                    reason="Web search is disabled; searching uploaded PDF documents.",
                    use_documents=True,
                    use_web_search=False,
                )

            if mentions_compare or doc_probe_score >= 0.22:
                return RouteDecision(
                    mode=RouteMode.HYBRID,
                    reason="Using both uploaded PDFs and live web search for comprehensive coverage.",
                    use_documents=True,
                    use_web_search=True,
                )

            return RouteDecision(
                mode=RouteMode.WEB_SEARCH,
                reason="Query appears outside uploaded PDFs; searching the live web.",
                use_documents=False,
                use_web_search=True,
            )

        # 6. No PDFs uploaded yet -> Web search if enabled
        if web_search_enabled:
            return RouteDecision(
                mode=RouteMode.WEB_SEARCH,
                reason="No PDFs indexed; using live Tavily web search.",
                use_documents=False,
                use_web_search=True,
            )

        return RouteDecision(
            mode=RouteMode.WEB_SEARCH,
            reason="No PDFs are indexed and web search is currently disabled.",
            use_documents=False,
            use_web_search=False,
            web_blocked_by_toggle=True,
        )
