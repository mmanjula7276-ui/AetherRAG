"""Tests for PDF validation, multi-page extraction, empty/scanned detection, and chunking."""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz
import pytest

from services.pdf_processor import (
    chunk_pages,
    clean_extracted_text,
    extract_pdf_pages,
    validate_pdf_upload,
)


def _make_pdf_bytes(pages_text: list[str]) -> bytes:
    doc = fitz.open()
    for txt in pages_text:
        page = doc.new_page()
        if txt:
            page.insert_text((72, 72), txt, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def test_validate_pdf_upload_rejects_invalid_inputs() -> None:
    ok, msg = validate_pdf_upload("notes.txt", b"hello")
    assert not ok
    assert "Unsupported file type" in msg

    ok, msg = validate_pdf_upload("empty.pdf", b"")
    assert not ok
    assert "empty" in msg.lower()

    ok, msg = validate_pdf_upload("fake.pdf", b"not a pdf header")
    assert not ok
    assert "valid PDF" in msg

    ok, msg = validate_pdf_upload("huge.pdf", b"%PDF-1.4" + b"0" * (2 * 1024 * 1024), max_mb=1)
    assert not ok
    assert "limit" in msg.lower()


def test_extract_and_chunk_multipage_pdf(tmp_path: Path) -> None:
    p1 = (
        "AetherRAG Architecture Overview.\n\n"
        "The system uses a hybrid retrieval pipeline combining dense FAISS vector search "
        "with live Tavily web search. Documents are split along paragraph boundaries."
    )
    p2 = (
        "Evaluation Results.\n\n"
        "Latency averaged 120 milliseconds per query across 500 technical PDFs. "
        "Page-level citations improved factual verifiability significantly."
    )
    pdf_bytes = _make_pdf_bytes([p1, p2])
    ok, err = validate_pdf_upload("architecture.pdf", pdf_bytes)
    assert ok and err == ""

    pdf_path = tmp_path / "architecture.pdf"
    pdf_path.write_bytes(pdf_bytes)

    extracted = extract_pdf_pages(pdf_path)
    assert extracted.page_count == 2
    assert len(extracted.pages) == 2
    assert extracted.pages[0].page_number == 1
    assert extracted.pages[1].page_number == 2
    assert "AetherRAG Architecture Overview" in extracted.pages[0].text

    chunks = chunk_pages(
        doc_id="doc1",
        filename="architecture.pdf",
        pages=extracted.pages,
        chunk_size=180,
        chunk_overlap=30,
    )
    assert len(chunks) >= 2
    assert all(c.filename == "architecture.pdf" for c in chunks)
    assert {c.page_number for c in chunks} == {1, 2}


def test_empty_pdf_detection(tmp_path: Path) -> None:
    pdf_bytes = _make_pdf_bytes([""])
    pdf_path = tmp_path / "blank.pdf"
    pdf_path.write_bytes(pdf_bytes)

    extracted = extract_pdf_pages(pdf_path)
    assert extracted.page_count == 1
    assert extracted.total_chars == 0
    assert extracted.warnings


def test_clean_extracted_text_rejoins_hyphenation() -> None:
    raw = "Retrieval-augmented genera-\ntion improves factual accuracy.\n\n\nSecond   paragraph."
    cleaned = clean_extracted_text(raw)
    assert "generation" in cleaned
    assert "Second paragraph." in cleaned
