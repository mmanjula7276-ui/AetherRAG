"""Tests for SSRF protection, HTML extraction, error handling, and live webpage access."""

from __future__ import annotations

from services.website_extractor import WebsiteExtractor, _extract_from_html, validate_safe_url


def test_ssrf_url_validation_blocks_internal_targets() -> None:
    for bad in (
        "",
        "ftp://example.com/file",
        "file:///etc/passwd",
        "http://localhost:8080/admin",
        "http://127.0.0.1:11434/api/tags",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/secret",
        "http://192.168.1.1/",
        "http://user:pass@example.com/",
        "http://internal.local/status",
    ):
        ok, err = validate_safe_url(bad)
        assert not ok, f"Expected unsafe URL to be blocked: {bad}"
        assert err


def test_html_boilerplate_removal_and_article_extraction() -> None:
    sample_html = """
    <html>
      <head>
        <title>Understanding Agentic RAG</title>
        <meta name="description" content="A deep dive into agentic retrieval.">
      </head>
      <body>
        <nav><a href="/">Home</a><a href="/about">About</a></nav>
        <script>console.log("tracking");</script>
        <article>
          <h1>Understanding Agentic RAG</h1>
          <p>Agentic RAG combines semantic vector search with dynamic query routing and live web verification.</p>
          <p>By preserving document citations alongside web URLs, engineers prevent hallucinated claims.</p>
        </article>
        <footer>Copyright 2026 Example Corp</footer>
      </body>
    </html>
    """
    title, text, desc, _, _ = _extract_from_html(sample_html, "https://example.com/rag")
    assert title == "Understanding Agentic RAG"
    assert "dynamic query routing" in text
    assert "tracking" not in text
    assert "Copyright 2026" not in text
    assert "deep dive" in desc


def test_invalid_url_handled_without_crash() -> None:
    extractor = WebsiteExtractor()
    res = extractor.extract("http://127.0.0.1:9999/private")
    assert not res.success
    assert "blocked" in res.error.lower() or "private" in res.error.lower() or "local" in res.error.lower()


def test_live_website_extraction() -> None:
    extractor = WebsiteExtractor()
    res = extractor.extract("https://example.com", allow_playwright_fallback=False)
    assert res.success, f"Live extraction of example.com failed: {res.error}"
    assert "Example Domain" in res.title
    assert "documentation examples" in res.text.lower()
