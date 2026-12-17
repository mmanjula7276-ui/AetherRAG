"""Streamlit entrypoint for the Web-Enhanced RAG Intelligence System."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import streamlit as st

from config.settings import settings
from core.web_rag_pipeline import WebRAGPipeline
from database.chat_history import ChatHistoryStore
from database.document_metadata import DocumentMetadataStore
from services.embedding_service import EmbeddingService
from services.image_search import ImageSearchService
from services.query_router import QueryRouter
from services.retrieval_service import RetrievalService
from services.tavily_search import TavilySearchService
from services.vector_store import FAISSVectorStore
from services.website_extractor import WebsiteExtractor
from ui.chat_interface import render_chat_interface
from ui.sidebar import render_sidebar
from ui.styles import inject_styles

st.set_page_config(
    page_title="AetherRAG • Web-Enhanced Intelligence",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def _init_services():
    """Initialize persistent services once per Streamlit server process."""
    settings.ensure_directories()
    metadata_store = DocumentMetadataStore()
    vector_store = FAISSVectorStore()
    embedding_service = EmbeddingService()
    retrieval_service = RetrievalService(
        metadata_store=metadata_store,
        vector_store=vector_store,
        embedding_service=embedding_service,
    )
    extractor = WebsiteExtractor()
    tavily_service = TavilySearchService(extractor=extractor)
    image_service = ImageSearchService()
    router = QueryRouter()
    chat_store = ChatHistoryStore()
    pipeline = WebRAGPipeline(
        retrieval_service=retrieval_service,
        tavily_service=tavily_service,
        website_extractor=extractor,
        image_service=image_service,
        query_router=router,
        chat_store=chat_store,
    )
    return retrieval_service, chat_store, pipeline


def _ensure_session_state(chat_store: ChatHistoryStore) -> None:
    if "active_conversation_id" not in st.session_state:
        existing = chat_store.list_conversations()
        if existing:
            st.session_state["active_conversation_id"] = existing[0].conversation_id
        else:
            conv = chat_store.create_conversation()
            st.session_state["active_conversation_id"] = conv.conversation_id

    st.session_state.setdefault("web_search_enabled", True)
    st.session_state.setdefault("ollama_base_url", settings.ollama_base_url)
    st.session_state.setdefault("ollama_model", settings.ollama_model)
    st.session_state.setdefault("top_k", settings.default_top_k)
    st.session_state.setdefault("chunk_size", settings.chunk_size)
    st.session_state.setdefault("chunk_overlap", settings.chunk_overlap)


def main() -> None:
    inject_styles()
    retrieval_service, chat_store, pipeline = _init_services()
    _ensure_session_state(chat_store)

    def _switch_conv(conv_id: str) -> None:
        st.session_state["active_conversation_id"] = conv_id

    render_sidebar(
        retrieval_service=retrieval_service,
        chat_store=chat_store,
        on_switch_conversation=_switch_conv,
    )
    render_chat_interface(pipeline=pipeline, chat_store=chat_store)


if __name__ == "__main__":
    main()
