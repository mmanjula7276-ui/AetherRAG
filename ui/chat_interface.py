"""Main research chat workspace with welcome screen, URL bar, streaming, and image cards."""

from __future__ import annotations

import streamlit as st

from config.settings import settings
from core.web_rag_pipeline import WebRAGPipeline
from database.chat_history import ChatHistoryStore, ChatMessage
from ui.source_renderer import (
    render_citations_and_sources,
    render_primary_image,
    render_route_badge,
)


def _render_welcome_screen() -> None:
    st.markdown(
        """
        <div class="welcome-hero">
            <div class="welcome-title">Web-Enhanced RAG Intelligence</div>
            <p style="color:#94a3b8;font-size:0.96rem;margin-bottom:18px;">
                Ask questions across your uploaded PDFs, search the live internet with Tavily,
                extract real websites, or combine internal documents with current web intelligence.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            '<div class="capability-card">'
            "<strong>PDF Document RAG</strong><br>"
            '<span style="color:#94a3b8;font-size:0.82rem;">'
            "Upload multi-page or scanned PDFs with page-level citations."
            "</span></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="capability-card">'
            "<strong>Live Tavily Search</strong><br>"
            '<span style="color:#94a3b8;font-size:0.82rem;">'
            "Intelligent routing searches the web only when current info is needed."
            "</span></div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="capability-card">'
            "<strong>Website Extractor</strong><br>"
            '<span style="color:#94a3b8;font-size:0.82rem;">'
            "Paste any article URL for SSRF-safe extraction and Playwright fallback."
            "</span></div>",
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            '<div class="capability-card">'
            "<strong>Relevant Visuals</strong><br>"
            '<span style="color:#94a3b8;font-size:0.82rem;">'
            "Automatically finds and verifies one attributed image per topic."
            "</span></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("Try asking:")
    ex_cols = st.columns(3)
    examples = [
        "Explain the architecture described in my uploaded PDF.",
        "What are the latest developments in AI agents?",
        "Compare the technology in my PDF with the latest industry developments.",
    ]
    for col, prompt_text in zip(ex_cols, examples):
        with col:
            if st.button(prompt_text, use_container_width=True):
                st.session_state["pending_prompt"] = prompt_text
                st.rerun()


def _render_assistant_message(msg: ChatMessage) -> None:
    render_route_badge(msg.route_mode, msg.route_reason)
    ans_col, img_col = st.columns([2.2, 1.0], gap="medium")
    with ans_col:
        st.markdown(msg.content)
    with img_col:
        render_primary_image(msg.image)

    render_citations_and_sources(
        pdf_citations=msg.pdf_citations,
        web_sources=msg.web_sources,
        extracted_urls=msg.extracted_urls,
        retrieved_chunks=msg.retrieved_chunks,
    )


def render_chat_interface(
    pipeline: WebRAGPipeline,
    chat_store: ChatHistoryStore,
) -> None:
    """Render conversation messages, optional URL bar, chat input, and streaming responses."""
    active_id = st.session_state["active_conversation_id"]
    conv = chat_store.get_conversation(active_id)
    if conv is None:
        conv = chat_store.create_conversation()
        st.session_state["active_conversation_id"] = conv.conversation_id

    if not conv.messages:
        _render_welcome_screen()
    else:
        for msg in conv.messages:
            with st.chat_message(msg.role):
                if msg.role == "user":
                    st.markdown(msg.content)
                else:
                    _render_assistant_message(msg)

    # Optional dedicated URL input bar
    with st.container():
        url_col, hint_col = st.columns([3, 1])
        with url_col:
            explicit_url = st.text_input(
                "Optional Website URL to Extract",
                key="explicit_url_input",
                placeholder="https://example.com/article (optional — or paste a URL directly in chat)",
                label_visibility="collapsed",
            )
        with hint_col:
            if st.button("Summarize URL", use_container_width=True):
                if explicit_url.strip():
                    st.session_state["pending_prompt"] = (
                        f"Read this article and summarize its key points: {explicit_url.strip()}"
                    )
                    st.rerun()
                else:
                    st.warning("Enter a URL first.")

    user_input = st.chat_input("Ask about your PDFs, search the web, or paste a URL...")
    queued = st.session_state.pop("pending_prompt", None)
    prompt = user_input or queued

    if not prompt:
        return

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status_box = st.status("Routing and gathering intelligence...", expanded=True)
        try:
            result = pipeline.run_query(
                conversation_id=conv.conversation_id,
                user_query=prompt,
                web_search_enabled=st.session_state.get("web_search_enabled", True),
                top_k=int(st.session_state.get("top_k", settings.default_top_k)),
                explicit_url=explicit_url,
                ollama_base_url=st.session_state.get("ollama_base_url", settings.ollama_base_url),
                ollama_model=st.session_state.get("ollama_model", settings.ollama_model),
                status_callback=lambda s: status_box.write(s),
            )
            status_box.update(
                label=f"Route: {result.route.mode.value.replace('_', ' ').title()}",
                state="complete",
                expanded=False,
            )
        except Exception as exc:
            status_box.update(label="Pipeline error", state="error", expanded=True)
            st.error(f"Unexpected error: {exc}")
            return

        render_route_badge(result.route.mode.value, result.route.reason)

        for warn in result.warnings:
            st.warning(warn)

        ans_col, img_col = st.columns([2.2, 1.0], gap="medium")
        with img_col:
            render_primary_image(result.image.to_dict() if result.image else None)

        with ans_col:
            if result.answer_stream is not None:
                st.write_stream(result.answer_stream)
            else:
                st.markdown(result.full_answer)

        render_citations_and_sources(
            pdf_citations=result.built_context.pdf_citations,
            web_sources=result.built_context.web_sources,
            extracted_urls=result.built_context.extracted_urls,
            retrieved_chunks=result.built_context.retrieved_chunks,
        )
