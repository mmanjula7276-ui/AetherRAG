"""End-to-end acceptance tests covering all 8 functional and failure-handling scenarios."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import pymupdf as fitz

from core.web_rag_pipeline import WebRAGPipeline
from database.chat_history import ChatHistoryStore
from database.document_metadata import DocumentMetadataStore
from services.embedding_service import EmbeddingService
from services.image_search import ImageSearchService
from services.llm_service import BaseLLMProvider, LLMServiceError, OllamaLLMProvider
from services.query_router import RouteMode
from services.retrieval_service import RetrievalService
from services.tavily_search import TavilySearchService
from services.vector_store import FAISSVectorStore
from services.website_extractor import WebsiteExtractor


class _GroundedTestLLM(BaseLLMProvider):
    """Test LLM double that echoes grounded context & citations to verify pipeline wiring."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.last_messages: List[Dict[str, str]] = []

    def check_health(self) -> Tuple[bool, str]:
        return (not self.fail, "ok" if not self.fail else "offline")

    def list_models(self) -> List[str]:
        return ["test-model"]

    def stream_chat(self, messages: List[Dict[str, str]], temperature: float = 0.2) -> Iterator[str]:
        self.last_messages = messages
        if self.fail:
            raise LLMServiceError("Ollama is unreachable at http://localhost:11434.")
        user_msg = messages[-1]["content"]
        yield "Grounded response based on retrieved context. "
        if "=== UPLOADED PDF DOCUMENT CONTEXT ===" in user_msg:
            yield "[test_doc.pdf, p. 1] "
        if "=== LIVE WEB SEARCH RESULTS (TAVILY) ===" in user_msg:
            yield "[Web Source](https://example.com) "
        if "=== EXTRACTED WEBSITE CONTENT ===" in user_msg:
            yield "[Extracted Website] "


def _make_pdf(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def _build_pipeline(tmp_path: Path) -> WebRAGPipeline:
    meta = DocumentMetadataStore(db_path=tmp_path / "docs.db")
    vec = FAISSVectorStore(store_dir=tmp_path / "vec")
    embed = EmbeddingService()
    retrieval = RetrievalService(meta, vec, embed, uploads_dir=tmp_path / "uploads")
    extractor = WebsiteExtractor()
    tavily = TavilySearchService(extractor=extractor)
    image = ImageSearchService()
    chat = ChatHistoryStore(conversations_dir=tmp_path / "convs")
    return WebRAGPipeline(
        retrieval_service=retrieval,
        tavily_service=tavily,
        website_extractor=extractor,
        image_service=image,
        chat_store=chat,
    )


def test_acceptance_pdf_combined_followup_persistence_and_failures(tmp_path: Path) -> None:
    pipeline = _build_pipeline(tmp_path)
    llm = _GroundedTestLLM()

    # Ingest real PDF
    pdf_bytes = _make_pdf(
        "Orion-X Architecture: Uses a dual-encoder transformer with FAISS HNSW indexing for local RAG."
    )
    ingest = pipeline.retrieval_service.ingest_pdf("orion_architecture.pdf", pdf_bytes)
    assert ingest.success

    conv = pipeline.chat_store.create_conversation("Acceptance Run")

    # TEST 1: PDF RAG
    res1 = pipeline.run_query(
        conversation_id=conv.conversation_id,
        user_query="Explain the architecture described in my uploaded PDF.",
        llm_provider=llm,
    )
    assert res1.route.mode == RouteMode.DOCUMENT_RAG
    ans1 = "".join(res1.answer_stream)
    assert ans1
    assert res1.built_context.pdf_citations
    assert res1.built_context.pdf_citations[0]["filename"] == "orion_architecture.pdf"
    assert res1.built_context.pdf_citations[0]["page_number"] == 1

    # TEST 6: Follow-up context retention
    res_follow = pipeline.run_query(
        conversation_id=conv.conversation_id,
        user_query="What indexing method does it use?",
        llm_provider=llm,
    )
    assert res_follow.route.mode == RouteMode.DOCUMENT_RAG
    "".join(res_follow.answer_stream)
    # Verify prior turn was passed into LLM history
    assert any("Explain the architecture" in m["content"] for m in llm.last_messages)

    # TEST 2: Live Web Search
    res2 = pipeline.run_query(
        conversation_id=conv.conversation_id,
        user_query="What are the latest developments in AI agents?",
        llm_provider=llm,
    )
    assert res2.route.mode == RouteMode.WEB_SEARCH
    "".join(res2.answer_stream)
    assert len(res2.built_context.web_sources) >= 1

    # TEST 3: Website Extraction
    res3 = pipeline.run_query(
        conversation_id=conv.conversation_id,
        user_query="Read this article and summarize it: https://example.com",
        llm_provider=llm,
    )
    assert res3.route.mode == RouteMode.URL_EXTRACT
    "".join(res3.answer_stream)
    assert res3.built_context.extracted_urls
    assert "Example Domain" in res3.built_context.extracted_urls[0]["title"]

    # TEST 4: Combined PDF + Web RAG
    res4 = pipeline.run_query(
        conversation_id=conv.conversation_id,
        user_query="Compare the technology in my PDF with the latest industry developments.",
        llm_provider=llm,
    )
    assert res4.route.mode == RouteMode.HYBRID
    "".join(res4.answer_stream)
    assert res4.built_context.pdf_citations
    assert res4.built_context.web_sources
    assert "=== UPLOADED PDF DOCUMENT CONTEXT ===" in res4.built_context.context_text
    assert "=== LIVE WEB SEARCH RESULTS (TAVILY) ===" in res4.built_context.context_text

    # TEST 5: Image Retrieval
    img = pipeline.image_service.find_primary_image("James Webb Space Telescope")
    assert img is not None
    assert img.url.startswith("http")
    assert img.source_url

    # TEST 7: Persistence across restart
    restarted = _build_pipeline(tmp_path)
    assert len(restarted.retrieval_service.list_documents()) == 1
    reloaded_conv = restarted.chat_store.get_conversation(conv.conversation_id)
    assert reloaded_conv is not None
    assert len(reloaded_conv.messages) >= 8

    # TEST 8: Failure Handling (unavailable Ollama, invalid URL)
    real_bad_ollama = OllamaLLMProvider(base_url="http://127.0.0.1:19999", model="nonexistent")
    healthy, health_msg = real_bad_ollama.check_health()
    assert not healthy and "Cannot connect" in health_msg

    res_fail_llm = pipeline.run_query(
        conversation_id=conv.conversation_id,
        user_query="Explain the architecture in my PDF.",
        llm_provider=real_bad_ollama,
    )
    fail_out = "".join(res_fail_llm.answer_stream)
    assert "unreachable" in fail_out.lower() or "connect" in fail_out.lower()

    res_bad_url = pipeline.run_query(
        conversation_id=conv.conversation_id,
        user_query="Read this URL: http://127.0.0.1:8080/secret",
        llm_provider=llm,
    )
    assert res_bad_url.route.mode == RouteMode.URL_EXTRACT
    assert res_bad_url.error
