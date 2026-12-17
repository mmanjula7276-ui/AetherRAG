"""Sidebar UI for conversations, PDF ingestion/management, Ollama LLM, and settings."""

from __future__ import annotations

import html
from typing import Callable

import streamlit as st

from config.settings import settings
from database.chat_history import ChatHistoryStore
from services.llm_service import OllamaLLMProvider
from services.retrieval_service import RetrievalService


@st.cache_data(ttl=20, show_spinner=False)
def _cached_ollama_status(base_url: str, model: str) -> tuple[list[str], bool, str]:
    """Fetch installed Ollama models and health status with short TTL caching."""
    provider = OllamaLLMProvider(base_url=base_url, model=model)
    models = provider.list_models()
    healthy, msg = provider.check_health()
    return models, healthy, msg


def render_sidebar(
    retrieval_service: RetrievalService,
    chat_store: ChatHistoryStore,
    on_switch_conversation: Callable[[str], None],
) -> None:
    """Render the left navigation, document manager, and model configuration sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-card">
                <div class="brand-title">AetherRAG Intelligence</div>
                <div class="brand-subtitle">Web-Enhanced PDF & Live Research Assistant</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Conversation Controls
        col_new, col_clear = st.columns(2)
        with col_new:
            if st.button("New Chat", use_container_width=True, type="primary"):
                conv = chat_store.create_conversation()
                on_switch_conversation(conv.conversation_id)
                st.rerun()
        with col_clear:
            if st.button("Clear Chat", use_container_width=True):
                active_id = st.session_state.get("active_conversation_id")
                if active_id:
                    chat_store.clear_conversation(active_id)
                    st.rerun()

        # Conversation History
        st.markdown("### Conversations")
        conversations = chat_store.list_conversations()
        active_id = st.session_state.get("active_conversation_id")
        if not conversations:
            st.caption("No saved conversations yet.")
        else:
            for conv in conversations[:12]:
                c_col1, c_col2 = st.columns([5, 1])
                is_active = conv.conversation_id == active_id
                prefix = "● " if is_active else ""
                label = f"{prefix}{conv.title}"
                with c_col1:
                    if st.button(
                        label,
                        key=f"conv_select_{conv.conversation_id}",
                        use_container_width=True,
                    ):
                        on_switch_conversation(conv.conversation_id)
                        st.rerun()
                with c_col2:
                    if st.button(
                        "✕",
                        key=f"conv_del_{conv.conversation_id}",
                        help="Delete conversation",
                    ):
                        chat_store.delete_conversation(conv.conversation_id)
                        remaining = chat_store.list_conversations()
                        if conv.conversation_id == active_id:
                            if remaining:
                                on_switch_conversation(remaining[0].conversation_id)
                            else:
                                new_conv = chat_store.create_conversation()
                                on_switch_conversation(new_conv.conversation_id)
                        st.rerun()

        st.divider()

        # PDF Document Management
        st.markdown("### PDF Knowledge Base")
        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
            help=f"Max {settings.max_upload_mb} MB per file. Scanned PDFs attempt OCR automatically.",
        )
        if uploaded_files:
            if st.button("Index Uploaded PDFs", use_container_width=True):
                chunk_size = st.session_state.get("chunk_size", settings.chunk_size)
                chunk_overlap = st.session_state.get("chunk_overlap", settings.chunk_overlap)
                for uf in uploaded_files:
                    file_bytes = uf.getvalue()
                    with st.spinner(f"Indexing {uf.name}..."):
                        res = retrieval_service.ingest_pdf(
                            filename=uf.name,
                            file_bytes=file_bytes,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                        )
                    if res.success and res.duplicate:
                        st.info(res.message)
                    elif res.success:
                        st.success(res.message)
                        for w in res.warnings:
                            st.warning(w)
                    else:
                        st.error(res.message)
                        for w in res.warnings:
                            st.warning(w)

        docs = retrieval_service.list_documents()
        total_chunks = retrieval_service.vector_store.count()
        st.caption(f"Indexed: **{len(docs)}** PDF(s) • **{total_chunks}** vector chunk(s)")

        if docs:
            for doc in docs:
                d_col1, d_col2 = st.columns([5, 1])
                with d_col1:
                    ocr_tag = " • OCR" if doc.ocr_used else ""
                    status_tag = "Ready" if doc.status == "indexed" else doc.status.upper()
                    st.markdown(
                        f'<div class="doc-card">'
                        f'<div class="doc-name">{html.escape(doc.filename)}</div>'
                        f'<div class="doc-meta">{status_tag} • {doc.page_count}p • {doc.chunk_count} chunks{ocr_tag}</div>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                with d_col2:
                    if st.button(
                        "🗑",
                        key=f"del_doc_{doc.doc_id}",
                        help=f"Remove {doc.filename}",
                    ):
                        retrieval_service.remove_document(doc.doc_id)
                        st.rerun()

        st.divider()

        # Web Search & LLM Controls
        st.markdown("### Intelligence Controls")
        st.session_state["web_search_enabled"] = st.toggle(
            "Enable Live Web Search (Tavily)",
            value=st.session_state.get("web_search_enabled", True),
            help="When off, queries stay local to PDFs (unless a direct URL is supplied).",
        )

        base_url = st.text_input(
            "Ollama Base URL",
            value=st.session_state.get("ollama_base_url", settings.ollama_base_url),
        ).strip()
        st.session_state["ollama_base_url"] = base_url or settings.ollama_base_url

        available_models, healthy, status_msg = _cached_ollama_status(
            st.session_state["ollama_base_url"],
            st.session_state.get("ollama_model", settings.ollama_model),
        )
        default_model = st.session_state.get("ollama_model", settings.ollama_model)
        if available_models:
            options = available_models if default_model in available_models else [default_model] + available_models
            selected_model = st.selectbox(
                "Ollama Model",
                options=options,
                index=options.index(default_model) if default_model in options else 0,
            )
        else:
            selected_model = st.text_input("Ollama Model", value=default_model)

        st.session_state["ollama_model"] = selected_model.strip() or settings.ollama_model

        if healthy:
            st.success(f"Ollama: {status_msg}")
        else:
            st.warning(status_msg)

        with st.expander("Retrieval Settings", expanded=False):
            st.session_state["top_k"] = st.slider(
                "Top-K PDF Chunks",
                min_value=1,
                max_value=12,
                value=int(st.session_state.get("top_k", settings.default_top_k)),
            )
            st.session_state["chunk_size"] = st.slider(
                "Chunk Size (chars)",
                min_value=300,
                max_value=2000,
                step=100,
                value=int(st.session_state.get("chunk_size", settings.chunk_size)),
            )
            st.session_state["chunk_overlap"] = st.slider(
                "Chunk Overlap (chars)",
                min_value=0,
                max_value=400,
                step=50,
                value=int(st.session_state.get("chunk_overlap", settings.chunk_overlap)),
            )
