"""SSRF-safe website fetching, HTML cleaning, article extraction, and Playwright fallback."""

from __future__ import annotations

import ipaddress
import re
import socket
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from config.settings import settings

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36 ResearchAssistant/1.0"
)

MAX_HTML_BYTES = 3 * 1024 * 1024  # 3 MB safety limit
BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain", "0.0.0.0"}


@dataclass
class ExtractedWebPage:
    """Extracted content and metadata from a real web page."""

    url: str
    final_url: str
    title: str
    text: str
    description: str = ""
    author: str = ""
    published_date: str = ""
    method: str = "requests"  # "requests" | "playwright"
    success: bool = True
    error: str = ""
    warnings: List[str] = field(default_factory=list)


def _is_forbidden_ip(ip_str: str) -> bool:
    """Return True if IP is private, loopback, link-local, multicast, or reserved."""
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_safe_url(url: str) -> Tuple[bool, str]:
    """Validate URL syntax and block SSRF targets (localhost, private IPs, unsafe schemes)."""
    if not url or not isinstance(url, str):
        return False, "URL is empty."

    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        return False, "Only http:// and https:// URLs are supported."
    if not parsed.netloc or not parsed.hostname:
        return False, "Invalid URL: missing domain name."
    if parsed.username or parsed.password:
        return False, "URLs containing embedded credentials are not allowed."

    hostname = parsed.hostname.lower().strip(".")
    if (
        hostname in BLOCKED_HOSTNAMES
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
        or hostname.endswith(".localhost")
    ):
        return False, f"Access to internal or local host '{hostname}' is blocked."

    # Reject raw private IP literals immediately
    try:
        ipaddress.ip_address(hostname)
        if _is_forbidden_ip(hostname):
            return False, f"Access to private or reserved IP '{hostname}' is blocked."
        return True, ""
    except ValueError:
        pass

    # Resolve DNS and verify all returned IP addresses are public
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        addr_info = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        return False, f"Could not resolve hostname '{hostname}': {exc}"

    if not addr_info:
        return False, f"No network addresses resolved for '{hostname}'."

    for item in addr_info:
        resolved_ip = item[4][0]
        # Strip IPv6 zone index if present
        resolved_ip = resolved_ip.split("%")[0]
        if _is_forbidden_ip(resolved_ip):
            return (
                False,
                f"Target '{hostname}' resolves to a restricted IP address ({resolved_ip}).",
            )

    return True, ""


def _check_robots_txt(url: str, timeout: int = 4) -> Tuple[bool, str]:
    """Check robots.txt politely. Allow on missing/unparseable robots.txt."""
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    ok, _ = validate_safe_url(robots_url)
    if not ok:
        return False, "Robots check blocked by URL safety policy."
    try:
        resp = requests.get(
            robots_url,
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
            allow_redirects=False,
        )
        if resp.status_code == 200 and resp.text:
            rp = RobotFileParser()
            rp.parse(resp.text.splitlines())
            if not rp.can_fetch(USER_AGENT, url) and not rp.can_fetch("*", url):
                return (
                    False,
                    f"Automated access to this path is disallowed by {parsed.netloc}/robots.txt.",
                )
    except requests.RequestException:
        # Fail-open only when robots.txt itself is unreachable
        pass
    return True, ""


def _safe_get_with_redirects(
    url: str, timeout: int, max_redirects: int = 5
) -> Tuple[Optional[requests.Response], str]:
    """Perform HTTP GET while validating every redirect hop against SSRF rules."""
    current_url = url
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    for _ in range(max_redirects + 1):
        ok, err = validate_safe_url(current_url)
        if not ok:
            return None, err

        resp = requests.get(
            current_url,
            headers=headers,
            timeout=timeout,
            allow_redirects=False,
            stream=True,
        )
        if resp.is_redirect or resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("Location", "").strip()
            resp.close()
            if not location:
                return None, "Received redirect response without a Location header."
            current_url = urljoin(current_url, location)
            continue

        return resp, ""

    return None, "Too many redirects while fetching the URL."


def _clean_text(text: str) -> str:
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()


def _extract_from_html(html: str, url: str) -> Tuple[str, str, str, str, str]:
    """Parse HTML and extract (title, main_text, description, author, published_date)."""
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:
        soup = BeautifulSoup(html, "html.parser")

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    og_title = soup.find("meta", attrs={"property": "og:title"})
    if og_title and og_title.get("content") and not title:
        title = og_title["content"].strip()

    desc = ""
    meta_desc = soup.find("meta", attrs={"name": "description"}) or soup.find(
        "meta", attrs={"property": "og:description"}
    )
    if meta_desc and meta_desc.get("content"):
        desc = meta_desc["content"].strip()

    author = ""
    meta_author = soup.find("meta", attrs={"name": "author"})
    if meta_author and meta_author.get("content"):
        author = meta_author["content"].strip()

    pub_date = ""
    meta_date = soup.find("meta", attrs={"property": "article:published_time"}) or soup.find(
        "meta", attrs={"name": "date"}
    )
    if meta_date and meta_date.get("content"):
        pub_date = meta_date["content"].strip()

    # Strip boilerplate tags
    for tag in soup(
        [
            "script",
            "style",
            "noscript",
            "svg",
            "iframe",
            "nav",
            "footer",
            "header",
            "aside",
            "form",
            "button",
        ]
    ):
        tag.decompose()

    # Strip elements whose class/id strongly indicate chrome/ads/menus
    noise_pattern = re.compile(
        r"(cookie|banner|sidebar|breadcrumb|navbar|menu|social|share|promo|advert|popup|modal)",
        re.IGNORECASE,
    )
    for el in list(soup.find_all(True)):
        if getattr(el, "attrs", None) is None:
            continue
        attrs_str = " ".join(
            [
                str(el.get("id") or ""),
                " ".join(el.get("class") or []) if isinstance(el.get("class"), list) else str(el.get("class") or ""),
            ]
        )
        if attrs_str and noise_pattern.search(attrs_str):
            # Only remove if it doesn't wrap the main article
            if el.name not in ("html", "body", "main", "article") and len(el.get_text(" ", strip=True)) < 1500:
                el.decompose()

    # Locate primary content container
    container = (
        soup.find("article")
        or soup.find("main")
        or soup.find(attrs={"role": "main"})
        or soup.body
        or soup
    )

    # Extract meaningful text blocks
    blocks: List[str] = []
    seen = set()
    for node in container.find_all(["h1", "h2", "h3", "h4", "p", "li", "blockquote", "pre"]):
        txt = node.get_text(" ", strip=True)
        txt = re.sub(r"\s+", " ", txt).strip()
        if len(txt) < 20 and node.name not in ("h1", "h2", "h3"):
            continue
        if txt not in seen:
            seen.add(txt)
            blocks.append(txt)

    if blocks:
        main_text = "\n\n".join(blocks)
    else:
        main_text = _clean_text(container.get_text("\n", strip=True))

    if len(main_text) > settings.max_extracted_chars:
        main_text = main_text[: settings.max_extracted_chars].rsplit(" ", 1)[0] + "..."

    return title or url, main_text, desc, author, pub_date


def _looks_like_js_shell(html: str, extracted_text: str) -> bool:
    """Heuristic check for client-side rendered SPAs where static HTML lacks body text."""
    if len(extracted_text) >= 300:
        return False
    markers = (
        "enable javascript",
        "you need to enable javascript",
        'id="__next"',
        'id="root"',
        'id="app"',
        "window.__INITIAL_STATE__",
    )
    lowered = html.lower()
    return any(m.lower() in lowered for m in markers) or len(extracted_text) < 120


def _extract_with_playwright(url: str, timeout_ms: int = 15000) -> Tuple[Optional[str], str, str]:
    """Render a JS-heavy page via headless Chromium with SSRF route filtering."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None, url, "Playwright is not installed."

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(user_agent=USER_AGENT)
            page = context.new_page()

            def _route_guard(route):
                req_url = route.request.url
                if req_url.startswith(("http://", "https://")):
                    ok, _ = validate_safe_url(req_url)
                    if not ok:
                        route.abort()
                        return
                route.continue_()

            page.route("**/*", _route_guard)
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            try:
                page.wait_for_load_state("networkidle", timeout=5000)
            except Exception:
                pass
            html = page.content()
            final_url = page.url
            browser.close()
            return html, final_url, ""
    except Exception as exc:
        msg = str(exc)
        if "Executable doesn't exist" in msg or "playwright install" in msg.lower():
            return None, url, "Playwright Chromium browser is not installed (run `playwright install chromium`)."
        return None, url, f"Playwright rendering failed: {exc}"


class WebsiteExtractor:
    """Extracts and caches readable content from real websites."""

    def __init__(self, timeout: Optional[int] = None, cache_ttl: Optional[int] = None) -> None:
        self.timeout = timeout or settings.request_timeout
        self.cache_ttl = cache_ttl or settings.cache_ttl_seconds
        self._cache: Dict[str, Tuple[float, ExtractedWebPage]] = {}

    def extract(self, url: str, allow_playwright_fallback: bool = True) -> ExtractedWebPage:
        """Fetch, validate, clean, and extract content from a single URL."""
        cleaned_url = (url or "").strip()
        if not cleaned_url:
            return ExtractedWebPage(
                url=url,
                final_url=url,
                title="",
                text="",
                success=False,
                error="Please provide a non-empty URL.",
            )

        if not cleaned_url.startswith(("http://", "https://")) and "." in cleaned_url:
            cleaned_url = f"https://{cleaned_url}"

        now = time.time()
        cached = self._cache.get(cleaned_url)
        if cached and (now - cached[0]) < self.cache_ttl:
            return cached[1]

        ok, err = validate_safe_url(cleaned_url)
        if not ok:
            return ExtractedWebPage(
                url=cleaned_url,
                final_url=cleaned_url,
                title="",
                text="",
                success=False,
                error=err,
            )

        robots_ok, robots_err = _check_robots_txt(cleaned_url)
        if not robots_ok:
            return ExtractedWebPage(
                url=cleaned_url,
                final_url=cleaned_url,
                title="",
                text="",
                success=False,
                error=robots_err,
            )

        warnings: List[str] = []
        try:
            resp, req_err = _safe_get_with_redirects(cleaned_url, timeout=self.timeout)
        except requests.Timeout:
            return ExtractedWebPage(
                url=cleaned_url,
                final_url=cleaned_url,
                title="",
                text="",
                success=False,
                error=f"Request timed out after {self.timeout}s while accessing '{cleaned_url}'.",
            )
        except requests.RequestException as exc:
            return ExtractedWebPage(
                url=cleaned_url,
                final_url=cleaned_url,
                title="",
                text="",
                success=False,
                error=f"Network error accessing '{cleaned_url}': {exc}",
            )

        if resp is None:
            return ExtractedWebPage(
                url=cleaned_url,
                final_url=cleaned_url,
                title="",
                text="",
                success=False,
                error=req_err or "Failed to fetch webpage.",
            )

        final_url = resp.url
        status = resp.status_code

        if status in (401, 403):
            resp.close()
            return ExtractedWebPage(
                url=cleaned_url,
                final_url=final_url,
                title="",
                text="",
                success=False,
                error=(
                    f"Access blocked by website (HTTP {status}). "
                    "The site restricts automated extraction."
                ),
            )
        if status == 429:
            resp.close()
            return ExtractedWebPage(
                url=cleaned_url,
                final_url=final_url,
                title="",
                text="",
                success=False,
                error="Website rate-limited the request (HTTP 429). Please retry later.",
            )
        if status >= 400:
            resp.close()
            return ExtractedWebPage(
                url=cleaned_url,
                final_url=final_url,
                title="",
                text="",
                success=False,
                error=f"Website returned HTTP {status} error.",
            )

        content_type = resp.headers.get("Content-Type", "").lower()
        if "text/html" not in content_type and "application/xhtml" not in content_type and "text/plain" not in content_type:
            resp.close()
            return ExtractedWebPage(
                url=cleaned_url,
                final_url=final_url,
                title="",
                text="",
                success=False,
                error=f"Unsupported content type '{content_type or 'unknown'}' for webpage extraction.",
            )

        # Read up to MAX_HTML_BYTES safely
        chunks = []
        total = 0
        for chunk in resp.iter_content(chunk_size=32768):
            if not chunk:
                continue
            chunks.append(chunk)
            total += len(chunk)
            if total >= MAX_HTML_BYTES:
                warnings.append("Webpage HTML was truncated at 3 MB safety limit.")
                break
        encoding = resp.encoding or resp.apparent_encoding or "utf-8"
        raw_html = b"".join(chunks).decode(encoding, errors="replace")
        resp.close()

        if "text/plain" in content_type:
            plain = _clean_text(raw_html)[: settings.max_extracted_chars]
            result = ExtractedWebPage(
                url=cleaned_url,
                final_url=final_url,
                title=final_url,
                text=plain,
                method="requests",
                success=bool(plain),
                error="" if plain else "Plaintext page was empty.",
                warnings=warnings,
            )
            self._cache[cleaned_url] = (now, result)
            return result

        title, main_text, desc, author, pub_date = _extract_from_html(raw_html, final_url)
        method = "requests"

        if allow_playwright_fallback and _looks_like_js_shell(raw_html, main_text):
            pw_html, pw_final_url, pw_err = _extract_with_playwright(final_url)
            if pw_html:
                pw_title, pw_text, pw_desc, pw_author, pw_date = _extract_from_html(
                    pw_html, pw_final_url
                )
                if len(pw_text) > len(main_text):
                    title = pw_title or title
                    main_text = pw_text
                    desc = pw_desc or desc
                    author = pw_author or author
                    pub_date = pw_date or pub_date
                    final_url = pw_final_url
                    method = "playwright"
            elif pw_err:
                warnings.append(pw_err)

        if not main_text:
            return ExtractedWebPage(
                url=cleaned_url,
                final_url=final_url,
                title=title,
                text="",
                description=desc,
                author=author,
                published_date=pub_date,
                method=method,
                success=False,
                error="No readable article content could be extracted from this page.",
                warnings=warnings,
            )

        result = ExtractedWebPage(
            url=cleaned_url,
            final_url=final_url,
            title=title,
            text=main_text,
            description=desc,
            author=author,
            published_date=pub_date,
            method=method,
            success=True,
            warnings=warnings,
        )
        self._cache[cleaned_url] = (now, result)
        return result

    def extract_many(self, urls: List[str], max_pages: int = 3) -> List[ExtractedWebPage]:
        """Extract content from multiple unique URLs."""
        results: List[ExtractedWebPage] = []
        seen = set()
        for u in urls:
            if u in seen:
                continue
            seen.add(u)
            results.append(self.extract(u))
            if len(results) >= max_pages:
                break
        return results
