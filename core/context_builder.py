"""Context assembly, citation extraction, and token/character budgeting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from config.settings import settings
from services.tavily_search import WebSearchResult
from services.vector_store import RetrievedChunk
from services.website_extractor import ExtractedWebPage


@dataclass
class BuiltContext:
    """Assembled prompt context plus structured citations for UI rendering."""

    context_text: str
    pdf_citations: List[Dict] = field(default_factory=list)
    web_sources: List[Dict] = field(default_factory=list)
    extracted_urls: List[Dict] = field(default_factory=list)
    retrieved_chunks: List[Dict] = field(default_factory=list)


class ContextBuilder:
    """Constructs bounded, clearly separated PDF and Web context blocks."""

    def __init__(self, max_chars: int | None = None) -> None:
        self.max_chars = max_chars or settings.max_context_chars

    def build(
        self,
        pdf_chunks: List[RetrievedChunk] | None = None,
        web_results: List[WebSearchResult] | None = None,
        extracted_pages: List[ExtractedWebPage] | None = None,
    ) -> BuiltContext:
        pdf_chunks = pdf_chunks or []
        web_results = web_results or []
        extracted_pages = extracted_pages or []

        sections: List[str] = []
        remaining = self.max_chars

        pdf_citations: List[Dict] = []
        seen_pdf_cites = set()
        retrieved_chunk_dicts: List[Dict] = []

        if pdf_chunks:
            pdf_lines = ["=== UPLOADED PDF DOCUMENT CONTEXT ==="]
            for idx, item in enumerate(pdf_chunks, start=1):
                c = item.chunk
                retrieved_chunk_dicts.append(item.to_dict())
                cite_key = (c.filename, c.page_number)
                if cite_key not in seen_pdf_cites:
                    seen_pdf_cites.add(cite_key)
                    pdf_citations.append(
                        {
                            "filename": c.filename,
                            "page_number": c.page_number,
                            "chunk_id": c.chunk_id,
                            "score": round(float(item.score), 4),
                        }
                    )
                block = (
                    f"[PDF {idx}] File: {c.filename} | Page: {c.page_number} "
                    f"| Relevance: {item.score:.3f}\n{c.text}"
                )
                if len(block) + 2 <= remaining:
                    pdf_lines.append(block)
                    remaining -= len(block) + 2
                elif remaining > 250:
                    pdf_lines.append(block[: remaining - 4] + "...")
                    remaining = 0
                    break
            sections.append("\n\n".join(pdf_lines))

        extracted_url_dicts: List[Dict] = []
        successful_pages = [p for p in extracted_pages if p.success and p.text]
        if successful_pages and remaining > 200:
            page_lines = ["=== EXTRACTED WEBSITE CONTENT ==="]
            for idx, page in enumerate(successful_pages, start=1):
                extracted_url_dicts.append(
                    {
                        "title": page.title,
                        "url": page.final_url,
                        "method": page.method,
                        "description": page.description,
                        "char_count": len(page.text),
                    }
                )
                block = (
                    f"[Website {idx}] Title: {page.title}\n"
                    f"URL: {page.final_url}\n"
                    f"Extraction Method: {page.method}\n"
                    f"Content:\n{page.text}"
                )
                if len(block) + 2 <= remaining:
                    page_lines.append(block)
                    remaining -= len(block) + 2
                elif remaining > 250:
                    page_lines.append(block[: remaining - 4] + "...")
                    remaining = 0
                    break
            sections.append("\n\n".join(page_lines))

        web_source_dicts: List[Dict] = []
        if web_results and remaining > 200:
            web_lines = ["=== LIVE WEB SEARCH RESULTS (TAVILY) ==="]
            for idx, res in enumerate(web_results, start=1):
                web_source_dicts.append(
                    {
                        "title": res.title,
                        "url": res.url,
                        "snippet": res.content[:320],
                        "score": round(float(res.score), 4),
                        "published_date": res.published_date,
                    }
                )
                body = res.extracted_full_text if res.extracted_full_text else res.content
                block = (
                    f"[Web {idx}] Title: {res.title}\n"
                    f"URL: {res.url}\n"
                    f"Relevance: {res.score:.3f}\n"
                    f"Content: {body}"
                )
                if len(block) + 2 <= remaining:
                    web_lines.append(block)
                    remaining -= len(block) + 2
                elif remaining > 250:
                    web_lines.append(block[: remaining - 4] + "...")
                    remaining = 0
                    break
            sections.append("\n\n".join(web_lines))

        return BuiltContext(
            context_text="\n\n".join(sections),
            pdf_citations=pdf_citations,
            web_sources=web_source_dicts,
            extracted_urls=extracted_url_dicts,
            retrieved_chunks=retrieved_chunk_dicts,
        )
