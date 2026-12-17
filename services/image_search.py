"""Independent image retrieval service returning the single most relevant verified image."""

from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
from PIL import Image

from config.settings import settings
from services.website_extractor import USER_AGENT, validate_safe_url

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"
UNSPLASH_SEARCH_URL = "https://api.unsplash.com/search/photos"
PEXELS_SEARCH_URL = "https://api.pexels.com/v1/search"

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "explain", "describe", "summarize", "summary", "read", "article", "this",
    "that", "these", "those", "about", "with", "from", "into", "compare",
    "between", "latest", "recent", "current", "developments", "news", "pdf",
    "document", "uploaded", "file", "my", "our", "your", "please", "tell",
    "give", "show", "find", "in", "on", "of", "for", "to", "and", "or",
    "can", "could", "would", "should", "do", "does", "did", "me", "us",
}

BAD_IMAGE_PATTERNS = (
    "logo", "favicon", "icon", "sprite", "avatar", "badge", "pixel",
    "spacer", "banner-ad", "1x1", "blank.", "placeholder", ".svg",
)


@dataclass
class ImageResult:
    """Single verified image with attribution and original source link."""

    url: str
    source_url: str
    attribution: str
    description: str
    provider: str
    width: int = 0
    height: int = 0

    def to_dict(self) -> dict:
        return {
            "url": self.url,
            "source_url": self.source_url,
            "attribution": self.attribution,
            "description": self.description,
            "provider": self.provider,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class _ImageCandidate:
    url: str
    source_url: str
    attribution: str
    description: str
    provider: str
    base_rank: float = 0.0


def build_image_search_query(user_query: str, page_title: str = "") -> str:
    """Identify the primary subject and build a concise image search query."""
    # Remove raw URLs from the user prompt
    no_urls = re.sub(r"https?://\S+", " ", user_query or "")
    source_text = page_title.strip() if page_title.strip() and len(no_urls.strip()) < 25 else no_urls
    if page_title.strip() and len(no_urls.strip().split()) <= 5:
        source_text = page_title.strip()

    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\+]*", source_text)
    keywords = [t for t in tokens if t.lower() not in STOPWORDS and len(t) > 1]

    if not keywords and page_title:
        tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\+]*", page_title)
        keywords = [t for t in tokens if t.lower() not in STOPWORDS and len(t) > 1]

    if not keywords:
        return ""
    return " ".join(keywords[:6])


class ImageSearchService:
    """Independent image retrieval, relevance ranking, and URL verification service."""

    def __init__(
        self,
        tavily_api_key: Optional[str] = None,
        unsplash_access_key: Optional[str] = None,
        pexels_api_key: Optional[str] = None,
        timeout: Optional[int] = None,
        cache_ttl: Optional[int] = None,
    ) -> None:
        self.tavily_api_key = (
            tavily_api_key if tavily_api_key is not None else settings.tavily_api_key
        ).strip()
        self.unsplash_access_key = (
            unsplash_access_key
            if unsplash_access_key is not None
            else settings.unsplash_access_key
        ).strip()
        self.pexels_api_key = (
            pexels_api_key if pexels_api_key is not None else settings.pexels_api_key
        ).strip()
        self.timeout = min(timeout or settings.request_timeout, 10)
        self.cache_ttl = cache_ttl or settings.cache_ttl_seconds
        self._cache: Dict[str, Tuple[float, Optional[ImageResult]]] = {}

    def _search_tavily_images(self, query: str) -> List[_ImageCandidate]:
        """Query Tavily directly for images with descriptions (independent of tavily_search.py)."""
        if not self.tavily_api_key:
            return []
        try:
            resp = requests.post(
                TAVILY_SEARCH_URL,
                json={
                    "api_key": self.tavily_api_key,
                    "query": query,
                    "max_results": 5,
                    "search_depth": "basic",
                    "include_images": True,
                    "include_image_descriptions": True,
                    "include_answer": False,
                },
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
        except Exception:
            return []

        candidates: List[_ImageCandidate] = []
        raw_images = data.get("images") or []
        page_results = data.get("results") or []
        fallback_source = page_results[0].get("url", "") if page_results else ""

        for idx, item in enumerate(raw_images):
            if isinstance(item, str):
                img_url = item.strip()
                desc = ""
            elif isinstance(item, dict):
                img_url = (item.get("url") or "").strip()
                desc = (item.get("description") or "").strip()
            else:
                continue

            if not img_url:
                continue
            domain = urlparse(img_url).netloc or "Web Source"
            # Try matching a page URL from results with the same domain
            matched_page = next(
                (r.get("url", "") for r in page_results if domain and domain in (r.get("url") or "")),
                fallback_source or img_url,
            )
            candidates.append(
                _ImageCandidate(
                    url=img_url,
                    source_url=matched_page,
                    attribution=f"Source: {domain}",
                    description=desc or query,
                    provider="Tavily Image Search",
                    base_rank=max(0.1, 1.0 - idx * 0.1),
                )
            )
        return candidates

    def _search_unsplash(self, query: str) -> List[_ImageCandidate]:
        if not self.unsplash_access_key:
            return []
        try:
            resp = requests.get(
                UNSPLASH_SEARCH_URL,
                params={"query": query, "per_page": 5, "orientation": "landscape"},
                headers={"Authorization": f"Client-ID {self.unsplash_access_key}"},
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                return []
            results = resp.json().get("results") or []
        except Exception:
            return []

        candidates: List[_ImageCandidate] = []
        for idx, item in enumerate(results):
            urls = item.get("urls") or {}
            img_url = urls.get("regular") or urls.get("small") or ""
            if not img_url:
                continue
            user = item.get("user") or {}
            author = user.get("name") or "Unsplash Contributor"
            source_url = (item.get("links") or {}).get("html") or img_url
            desc = item.get("alt_description") or item.get("description") or query
            candidates.append(
                _ImageCandidate(
                    url=img_url,
                    source_url=source_url,
                    attribution=f"Photo by {author} on Unsplash",
                    description=desc,
                    provider="Unsplash",
                    base_rank=max(0.1, 0.9 - idx * 0.1),
                )
            )
        return candidates

    def _search_pexels(self, query: str) -> List[_ImageCandidate]:
        if not self.pexels_api_key:
            return []
        try:
            resp = requests.get(
                PEXELS_SEARCH_URL,
                params={"query": query, "per_page": 5},
                headers={"Authorization": self.pexels_api_key},
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                return []
            photos = resp.json().get("photos") or []
        except Exception:
            return []

        candidates: List[_ImageCandidate] = []
        for idx, item in enumerate(photos):
            src = item.get("src") or {}
            img_url = src.get("large") or src.get("medium") or ""
            if not img_url:
                continue
            author = item.get("photographer") or "Pexels Contributor"
            candidates.append(
                _ImageCandidate(
                    url=img_url,
                    source_url=item.get("url") or img_url,
                    attribution=f"Photo by {author} on Pexels",
                    description=item.get("alt") or query,
                    provider="Pexels",
                    base_rank=max(0.1, 0.9 - idx * 0.1),
                )
            )
        return candidates

    def _search_wikimedia_commons(self, query: str) -> List[_ImageCandidate]:
        """Search Wikimedia Commons for real, attributed encyclopedic/technical images."""
        try:
            resp = requests.get(
                WIKIMEDIA_API_URL,
                params={
                    "action": "query",
                    "format": "json",
                    "generator": "search",
                    "gsrnamespace": "6",  # File namespace
                    "gsrsearch": query,
                    "gsrlimit": "6",
                    "prop": "imageinfo",
                    "iiprop": "url|extmetadata|mime|size",
                    "iiurlwidth": "900",
                },
                headers={"User-Agent": USER_AGENT},
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                return []
            pages = (resp.json().get("query") or {}).get("pages") or {}
        except Exception:
            return []

        candidates: List[_ImageCandidate] = []
        for idx, page in enumerate(pages.values()):
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = (info.get("mime") or "").lower()
            if not mime.startswith("image/") or "svg" in mime:
                continue
            img_url = info.get("thumburl") or info.get("url") or ""
            if not img_url:
                continue
            meta = info.get("extmetadata") or {}
            artist_raw = (meta.get("Artist") or {}).get("value", "")
            artist = re.sub(r"<[^>]+>", "", artist_raw).strip() or "Wikimedia Commons"
            license_name = (meta.get("LicenseShortName") or {}).get("value", "").strip()
            attrib = f"{artist} ({license_name})" if license_name else artist
            desc_raw = (meta.get("ImageDescription") or {}).get("value", "")
            desc = re.sub(r"<[^>]+>", "", desc_raw).strip() or page.get("title", "").replace("File:", "")
            candidates.append(
                _ImageCandidate(
                    url=img_url,
                    source_url=info.get("descriptionurl") or img_url,
                    attribution=attrib,
                    description=desc[:180],
                    provider="Wikimedia Commons",
                    base_rank=max(0.1, 0.85 - idx * 0.1),
                )
            )
        return candidates

    @staticmethod
    def _score_relevance(candidate: _ImageCandidate, query_terms: List[str]) -> float:
        """Prioritize topical relevance over aesthetics."""
        lower_url = candidate.url.lower()
        if any(pat in lower_url for pat in BAD_IMAGE_PATTERNS):
            return -1.0

        haystack = f"{candidate.description} {candidate.url}".lower()
        matches = sum(1 for term in query_terms if term.lower() in haystack)
        term_ratio = matches / max(1, len(query_terms))
        return candidate.base_rank + (term_ratio * 2.0)

    def _verify_image_url(self, url: str) -> Tuple[bool, int, int]:
        """Verify URL is SSRF-safe, reachable, and decodes as a valid non-tiny image."""
        ok, _ = validate_safe_url(url)
        if not ok:
            return False, 0, 0
        try:
            resp = requests.get(
                url,
                headers={"User-Agent": USER_AGENT, "Accept": "image/*,*/*;q=0.8"},
                timeout=min(self.timeout, 8),
                stream=True,
                allow_redirects=True,
            )
            if resp.status_code != 200:
                resp.close()
                return False, 0, 0

            # Verify final URL after redirects is also SSRF-safe
            ok_final, _ = validate_safe_url(resp.url)
            if not ok_final:
                resp.close()
                return False, 0, 0

            ctype = (resp.headers.get("Content-Type") or "").lower()
            if ctype and not ctype.startswith("image/"):
                resp.close()
                return False, 0, 0
            if "svg" in ctype:
                resp.close()
                return False, 0, 0

            chunks = []
            total = 0
            max_bytes = 8 * 1024 * 1024
            for chunk in resp.iter_content(chunk_size=32768):
                if not chunk:
                    continue
                chunks.append(chunk)
                total += len(chunk)
                if total > max_bytes:
                    resp.close()
                    return False, 0, 0
            resp.close()

            raw = b"".join(chunks)
            if len(raw) < 2048:
                return False, 0, 0

            with Image.open(io.BytesIO(raw)) as img:
                width, height = img.size
                if width < 120 or height < 80:
                    return False, 0, 0
                return True, width, height
        except Exception:
            return False, 0, 0

    def find_primary_image(
        self,
        user_query: str,
        page_title: str = "",
        override_query: str = "",
    ) -> Optional[ImageResult]:
        """Find, rank, verify, and return the single most relevant image for a query."""
        search_query = (override_query or build_image_search_query(user_query, page_title)).strip()
        if not search_query:
            return None

        cache_key = search_query.lower()
        now = time.time()
        cached = self._cache.get(cache_key)
        if cached and (now - cached[0]) < self.cache_ttl:
            return cached[1]

        candidates: List[_ImageCandidate] = []
        candidates.extend(self._search_tavily_images(search_query))
        if not candidates:
            candidates.extend(self._search_unsplash(search_query))
            candidates.extend(self._search_pexels(search_query))
        if not candidates:
            candidates.extend(self._search_wikimedia_commons(search_query))

        if not candidates:
            self._cache[cache_key] = (now, None)
            return None

        terms = [t for t in search_query.split() if len(t) > 1]
        scored = sorted(
            candidates,
            key=lambda c: self._score_relevance(c, terms),
            reverse=True,
        )

        # Verify candidates in priority order; return the single best valid image
        for cand in scored[:8]:
            if self._score_relevance(cand, terms) < 0:
                continue
            valid, width, height = self._verify_image_url(cand.url)
            if valid:
                result = ImageResult(
                    url=cand.url,
                    source_url=cand.source_url,
                    attribution=cand.attribution,
                    description=cand.description,
                    provider=cand.provider,
                    width=width,
                    height=height,
                )
                self._cache[cache_key] = (now, result)
                return result

        self._cache[cache_key] = (now, None)
        return None
