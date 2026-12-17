"""UI renderers for verified primary images, PDF citations, web sources, and context chunks."""

from __future__ import annotations

import html
from typing import Dict, List, Optional

import streamlit as st

ROUTE_LABELS = {
    "document_rag": ("Document RAG", "Answered from uploaded PDFs"),
    "web_search": ("Live Web Search", "Answered from Tavily live search"),
    "url_extract": ("Website Extraction", "Answered from extracted webpage"),
    "hybrid": ("Hybrid PDF + Web", "Combined PDF & web/URL intelligence"),
}


def render_route_badge(route_mode: str, route_reason: str = "") -> None:
    """Render a subtle pill showing which retrieval route was selected."""
    if not route_mode:
        return
    label, default_desc = ROUTE_LABELS.get(route_mode, (route_mode.upper(), ""))
    tooltip = html.escape(route_reason or default_desc)
    st.markdown(
        f'<span class="route-badge route-{html.escape(route_mode)}" title="{tooltip}">'
        f"{html.escape(label)}</span>",
        unsafe_allow_html=True,
    )


def render_primary_image(image_data: Optional[Dict]) -> None:
    """Render exactly one verified relevant image with attribution, or a clean empty state."""
    if not image_data or not image_data.get("url"):
        st.markdown(
            '<div class="image-empty">'
            "No verified relevant image found for this query."
            "</div>",
            unsafe_allow_html=True,
        )
        return

    img_url = image_data["url"]
    source_url = image_data.get("source_url") or img_url
    attribution = html.escape(image_data.get("attribution") or "Web source")
    description = html.escape(image_data.get("description") or "Relevant visual")
    provider = html.escape(image_data.get("provider") or "Image Search")

    with st.container():
        st.markdown('<div class="image-panel">', unsafe_allow_html=True)
        try:
            st.image(img_url, use_container_width=True)
        except Exception:
            st.markdown(
                '<div class="image-empty">Image could not be displayed (broken source URL).</div>',
                unsafe_allow_html=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)
            return

        safe_source = html.escape(source_url, quote=True)
        st.markdown(
            f'<div class="image-caption">'
            f"<strong>{description[:110]}</strong><br>"
            f"<span>{attribution} • {provider}</span><br>"
            f'<a href="{safe_source}" target="_blank" rel="noopener noreferrer" '
            f'style="color:#38bdf8;text-decoration:none;">View original source ↗</a>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)


def render_citations_and_sources(
    pdf_citations: List[Dict],
    web_sources: List[Dict],
    extracted_urls: List[Dict],
    retrieved_chunks: List[Dict],
) -> None:
    """Render separate PDF citations, web/URL sources, and expandable raw chunks."""
    if pdf_citations:
        st.markdown("**PDF References**")
        chips_html = []
        for cite in pdf_citations:
            fname = html.escape(str(cite.get("filename", "document.pdf")))
            page = cite.get("page_number", "?")
            score = cite.get("score", 0.0)
            chips_html.append(
                f'<span class="pdf-cite-chip">{fname} • p. {page} (sim {score:.2f})</span>'
            )
        st.markdown("".join(chips_html), unsafe_allow_html=True)

    if extracted_urls:
        st.markdown("**Extracted Website Sources**")
        for page in extracted_urls:
            title = html.escape(page.get("title") or page.get("url") or "Webpage")
            url = html.escape(page.get("url") or "", quote=True)
            method = html.escape(page.get("method") or "requests")
            chars = page.get("char_count", 0)
            desc = html.escape((page.get("description") or "")[:200])
            st.markdown(
                f'<div class="source-card">'
                f'<a class="source-title" href="{url}" target="_blank" rel="noopener noreferrer">{title} ↗</a>'
                f'<div class="source-snippet">{desc}</div>'
                f'<div class="source-meta">Method: {method} • Extracted {chars:,} chars</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    if web_sources:
        st.markdown("**Live Web Sources**")
        for src in web_sources:
            title = html.escape(src.get("title") or src.get("url") or "Source")
            url = html.escape(src.get("url") or "", quote=True)
            snippet = html.escape(src.get("snippet") or "")
            score = src.get("score", 0.0)
            pub = src.get("published_date") or ""
            pub_text = f" • Published: {html.escape(pub)}" if pub else ""
            st.markdown(
                f'<div class="source-card">'
                f'<a class="source-title" href="{url}" target="_blank" rel="noopener noreferrer">{title} ↗</a>'
                f'<div class="source-snippet">{snippet}</div>'
                f'<div class="source-meta">{url} • Relevance: {score:.2f}{pub_text}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    if retrieved_chunks:
        with st.expander(f"Retrieved PDF Context ({len(retrieved_chunks)} chunks)", expanded=False):
            for idx, chunk in enumerate(retrieved_chunks, start=1):
                fname = chunk.get("filename", "document.pdf")
                page = chunk.get("page_number", "?")
                score = chunk.get("score", 0.0)
                cid = chunk.get("chunk_id", "")
                st.markdown(
                    f"**Chunk {idx}** — `{fname}` (Page {page}, Similarity `{score:.3f}`, ID `{cid}`)"
                )
                st.code(chunk.get("text", ""), language=None)
