"""PDF validation, text extraction, OCR fallback, and boundary-aware chunking."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import pymupdf as fitz  # PyMuPDF
from PIL import Image

from config.settings import settings

try:
    import pytesseract
    from pytesseract import TesseractNotFoundError
except ImportError:  # pragma: no cover
    pytesseract = None
    TesseractNotFoundError = Exception


@dataclass
class PageText:
    """Extracted and cleaned text for a single PDF page."""

    page_number: int  # 1-based
    text: str
    ocr_used: bool = False


@dataclass
class PDFExtractionResult:
    """Full extraction output across all pages of a PDF."""

    pages: List[PageText]
    page_count: int
    ocr_used: bool
    total_chars: int
    warnings: List[str] = field(default_factory=list)


@dataclass
class DocumentChunk:
    """A single chunk of a PDF document ready for embedding."""

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    text: str
    char_count: int

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "page_number": self.page_number,
            "text": self.text,
            "char_count": self.char_count,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DocumentChunk":
        return cls(
            chunk_id=data["chunk_id"],
            doc_id=data["doc_id"],
            filename=data["filename"],
            page_number=int(data["page_number"]),
            text=data["text"],
            char_count=int(data.get("char_count", len(data["text"]))),
        )


def compute_sha256(file_bytes: bytes) -> str:
    """Return SHA-256 hex digest for deduplication."""
    return hashlib.sha256(file_bytes).hexdigest()


def validate_pdf_upload(
    filename: str,
    file_bytes: bytes,
    max_mb: int | None = None,
) -> Tuple[bool, str]:
    """Validate uploaded PDF filename, size, and magic header."""
    limit_mb = max_mb if max_mb is not None else settings.max_upload_mb
    if not filename or not filename.lower().endswith(".pdf"):
        return False, "Unsupported file type. Please upload a .pdf file."
    if not file_bytes:
        return False, f"File '{filename}' is empty (0 bytes)."
    max_bytes = limit_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        return (
            False,
            f"File '{filename}' exceeds the {limit_mb} MB limit "
            f"({len(file_bytes) / (1024 * 1024):.1f} MB).",
        )
    if not file_bytes.lstrip()[:8].startswith(b"%PDF-"):
        return False, f"File '{filename}' is not a valid PDF document."
    return True, ""


def clean_extracted_text(text: str) -> str:
    """Normalize extracted PDF text while preserving paragraph structure."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin words split across line breaks with a hyphen
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse spaces/tabs within lines
    text = re.sub(r"[ \t]+", " ", text)
    # Preserve double newlines as paragraph breaks; collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Clean trailing/leading spaces per line
    lines = [line.strip() for line in text.split("\n")]
    cleaned = "\n".join(lines).strip()
    return cleaned


def _ocr_page(page: fitz.Page) -> Tuple[str, str]:
    """Render a PDF page to an image and run Tesseract OCR."""
    if pytesseract is None:
        return "", "pytesseract is not installed; OCR fallback unavailable."
    try:
        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(img)
        return clean_extracted_text(text), ""
    except TesseractNotFoundError:
        return (
            "",
            "Scanned/image-only PDF detected, but Tesseract OCR binary is not installed on PATH.",
        )
    except Exception as exc:
        return "", f"OCR fallback failed on page {page.number + 1}: {exc}"


def extract_pdf_pages(file_path: Path) -> PDFExtractionResult:
    """Extract text page-by-page from a PDF, using OCR fallback on scanned pages."""
    pages: List[PageText] = []
    warnings: List[str] = []
    ocr_used = False
    ocr_warning_added = False

    with fitz.open(str(file_path)) as doc:
        page_count = len(doc)
        for idx in range(page_count):
            page = doc[idx]
            raw_text = page.get_text("text") or ""
            cleaned = clean_extracted_text(raw_text)
            page_ocr = False

            # Trigger OCR when a page appears scanned or has negligible selectable text
            if len(cleaned) < 30:
                ocr_text, ocr_warn = _ocr_page(page)
                if ocr_text:
                    cleaned = ocr_text
                    page_ocr = True
                    ocr_used = True
                elif ocr_warn and not ocr_warning_added:
                    warnings.append(ocr_warn)
                    ocr_warning_added = True

            if cleaned:
                pages.append(
                    PageText(
                        page_number=idx + 1,
                        text=cleaned,
                        ocr_used=page_ocr,
                    )
                )

    total_chars = sum(len(p.text) for p in pages)
    if total_chars == 0:
        warnings.append(
            "No extractable text was found in this PDF. It may be empty or scanned without OCR."
        )

    return PDFExtractionResult(
        pages=pages,
        page_count=page_count,
        ocr_used=ocr_used,
        total_chars=total_chars,
        warnings=warnings,
    )


def _split_paragraphs_and_sentences(text: str, max_len: int) -> List[str]:
    """Break text into atomic units preferring paragraph and sentence boundaries."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: List[str] = []

    for para in paragraphs:
        if len(para) <= max_len:
            units.append(para)
            continue

        # Split oversized paragraphs at sentence boundaries
        sentences = re.split(r"(?<=[.!?])\s+", para)
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) <= max_len:
                units.append(sent)
            else:
                # Hard word-level wrap as last resort
                words = sent.split()
                buf: List[str] = []
                buf_len = 0
                for word in words:
                    if buf_len + len(word) + 1 > max_len and buf:
                        units.append(" ".join(buf))
                        buf = [word]
                        buf_len = len(word)
                    else:
                        buf.append(word)
                        buf_len += len(word) + 1
                if buf:
                    units.append(" ".join(buf))
    return units


def chunk_pages(
    doc_id: str,
    filename: str,
    pages: List[PageText],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[DocumentChunk]:
    """Split extracted PDF pages into overlapping chunks while preserving page numbers."""
    target_size = max(150, chunk_size or settings.chunk_size)
    overlap = max(0, min(chunk_overlap if chunk_overlap is not None else settings.chunk_overlap, target_size // 2))

    chunks: List[DocumentChunk] = []

    for page in pages:
        units = _split_paragraphs_and_sentences(page.text, target_size)
        if not units:
            continue

        current_parts: List[str] = []
        current_len = 0
        chunk_idx = 0

        for unit in units:
            sep_len = 2 if current_parts else 0
            if current_parts and current_len + sep_len + len(unit) > target_size:
                chunk_text = "\n\n".join(current_parts).strip()
                if chunk_text:
                    chunk_idx += 1
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{doc_id}_p{page.page_number}_c{chunk_idx}",
                            doc_id=doc_id,
                            filename=filename,
                            page_number=page.page_number,
                            text=chunk_text,
                            char_count=len(chunk_text),
                        )
                    )

                # Carry trailing overlap text into next chunk
                if overlap > 0 and chunk_text:
                    tail = chunk_text[-overlap:]
                    # Align overlap to word boundary
                    space_pos = tail.find(" ")
                    if space_pos != -1 and len(tail) - space_pos > 20:
                        tail = tail[space_pos + 1 :]
                    current_parts = [tail]
                    current_len = len(tail)
                else:
                    current_parts = []
                    current_len = 0

            current_parts.append(unit)
            current_len += (2 if len(current_parts) > 1 else 0) + len(unit)

        if current_parts:
            chunk_text = "\n\n".join(current_parts).strip()
            if chunk_text:
                chunk_idx += 1
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc_id}_p{page.page_number}_c{chunk_idx}",
                        doc_id=doc_id,
                        filename=filename,
                        page_number=page.page_number,
                        text=chunk_text,
                        char_count=len(chunk_text),
                    )
                )

    return chunks
