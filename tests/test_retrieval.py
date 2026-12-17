"""Tests for FAISS persistence, embedding retrieval, deduplication, deletion, and chat store."""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz

from database.chat_history import ChatHistoryStore, ChatMessage
from database.document_metadata import DocumentMetadataStore
from services.embedding_service import EmbeddingService
from services.retrieval_service import RetrievalService
from services.vector_store import FAISSVectorStore


def _build_pdf(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_retrieval_ingestion_persistence_and_deletion(tmp_path: Path) -> None:
    meta_store = DocumentMetadataStore(db_path=tmp_path / "docs.db")
    vec_store = FAISSVectorStore(store_dir=tmp_path / "vec")
    embed_svc = EmbeddingService()
    uploads = tmp_path / "uploads"

    service = RetrievalService(
        metadata_store=meta_store,
        vector_store=vec_store,
        embedding_service=embed_svc,
        uploads_dir=uploads,
    )

    pdf_bytes = _build_pdf([
        "Quantum Neural Routing uses sparse gating networks to route queries efficiently.",
        "Page two describes FAISS cosine similarity search with normalized embeddings.",
    ])

    res1 = service.ingest_pdf("quantum_rag.pdf", pdf_bytes)
    assert res1.success and not res1.duplicate
    assert res1.document is not None
    assert res1.document.page_count == 2
    assert res1.document.chunk_count >= 2

    # Deduplication check
    res_dup = service.ingest_pdf("quantum_rag_copy.pdf", pdf_bytes)
    assert res_dup.success and res_dup.duplicate

    # Retrieval check
    hits = service.retrieve("How does Quantum Neural Routing work?", top_k=3)
    assert hits
    assert hits[0].chunk.filename == "quantum_rag.pdf"
    assert hits[0].chunk.page_number in (1, 2)

    # Simulate application restart by instantiating fresh stores pointing to same disk paths
    meta_reloaded = DocumentMetadataStore(db_path=tmp_path / "docs.db")
    vec_reloaded = FAISSVectorStore(store_dir=tmp_path / "vec")
    service_reloaded = RetrievalService(
        metadata_store=meta_reloaded,
        vector_store=vec_reloaded,
        embedding_service=embed_svc,
        uploads_dir=uploads,
    )
    assert len(service_reloaded.list_documents()) == 1
    hits_reloaded = service_reloaded.retrieve("FAISS cosine similarity", top_k=2)
    assert hits_reloaded
    assert hits_reloaded[0].chunk.page_number == 2

    # Deletion check
    removed = service_reloaded.remove_document(res1.document.doc_id)
    assert removed
    assert service_reloaded.vector_store.count() == 0
    assert service_reloaded.list_documents() == []


def test_chat_history_persistence_across_restart(tmp_path: Path) -> None:
    conv_dir = tmp_path / "conversations"
    store1 = ChatHistoryStore(conversations_dir=conv_dir)
    conv = store1.create_conversation()
    store1.append_message(conv.conversation_id, ChatMessage(role="user", content="Explain the PDF architecture."))
    store1.append_message(
        conv.conversation_id,
        ChatMessage(
            role="assistant",
            content="It uses sparse gating [quantum_rag.pdf, p. 1].",
            route_mode="document_rag",
            pdf_citations=[{"filename": "quantum_rag.pdf", "page_number": 1, "score": 0.88}],
        ),
    )

    # Simulate restart
    store2 = ChatHistoryStore(conversations_dir=conv_dir)
    loaded = store2.get_conversation(conv.conversation_id)
    assert loaded is not None
    assert len(loaded.messages) == 2
    assert loaded.messages[1].pdf_citations[0]["page_number"] == 1
    history = store2.get_recent_history(conv.conversation_id)
    assert len(history) == 2
