"""High-level PDF ingestion, deduplication, and vector retrieval service."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from config.settings import settings
from database.document_metadata import DocumentMetadataStore, DocumentRecord
from services.embedding_service import EmbeddingService
from services.pdf_processor import (
    chunk_pages,
    compute_sha256,
    extract_pdf_pages,
    validate_pdf_upload,
)
from services.vector_store import FAISSVectorStore, RetrievedChunk


@dataclass
class IngestResult:
    """Outcome of attempting to upload and index a PDF document."""

    success: bool
    message: str
    document: Optional[DocumentRecord] = None
    duplicate: bool = False
    warnings: List[str] = field(default_factory=list)


class RetrievalService:
    """Coordinates PDF ingestion, persistence, deletion, and semantic retrieval."""

    def __init__(
        self,
        metadata_store: Optional[DocumentMetadataStore] = None,
        vector_store: Optional[FAISSVectorStore] = None,
        embedding_service: Optional[EmbeddingService] = None,
        uploads_dir: Optional[Path] = None,
    ) -> None:
        self.metadata_store = metadata_store or DocumentMetadataStore()
        self.vector_store = vector_store or FAISSVectorStore()
        self.embedding_service = embedding_service or EmbeddingService()
        self.uploads_dir = uploads_dir or settings.uploads_dir
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_filename(filename: str) -> str:
        name = Path(filename).name
        return re.sub(r"[^a-zA-Z0-9._-]", "_", name)

    def ingest_pdf(
        self,
        filename: str,
        file_bytes: bytes,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> IngestResult:
        """Validate, deduplicate, extract, chunk, embed, and index a PDF."""
        ok, err = validate_pdf_upload(filename, file_bytes)
        if not ok:
            return IngestResult(success=False, message=err)

        file_hash = compute_sha256(file_bytes)
        existing = self.metadata_store.get_by_hash(file_hash)
        if existing is not None:
            return IngestResult(
                success=True,
                duplicate=True,
                document=existing,
                message=(
                    f"'{filename}' matches already-indexed document "
                    f"'{existing.filename}' ({existing.chunk_count} chunks)."
                ),
            )

        doc_id = str(uuid.uuid4())[:10]
        safe_name = self._safe_filename(filename)
        dest_path = self.uploads_dir / f"{doc_id}_{safe_name}"
        dest_path.write_bytes(file_bytes)

        try:
            extraction = extract_pdf_pages(dest_path)
        except Exception as exc:
            if dest_path.exists():
                dest_path.unlink()
            return IngestResult(
                success=False,
                message=f"Failed to read '{filename}': {exc}",
            )

        if extraction.total_chars == 0:
            record = DocumentRecord(
                doc_id=doc_id,
                filename=Path(filename).name,
                file_hash=file_hash,
                file_size_bytes=len(file_bytes),
                page_count=extraction.page_count,
                chunk_count=0,
                ocr_used=extraction.ocr_used,
                status="empty",
                file_path=str(dest_path),
                uploaded_at=self.metadata_store.now_iso(),
                error_message="; ".join(extraction.warnings),
            )
            self.metadata_store.add_document(record)
            return IngestResult(
                success=False,
                document=record,
                message=(
                    f"'{filename}' contained no extractable text "
                    f"(pages: {extraction.page_count})."
                ),
                warnings=extraction.warnings,
            )

        chunks = chunk_pages(
            doc_id=doc_id,
            filename=Path(filename).name,
            pages=extraction.pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            return IngestResult(
                success=False,
                message=f"'{filename}' produced 0 chunks after processing.",
                warnings=extraction.warnings,
            )

        embeddings = self.embedding_service.embed_texts([c.text for c in chunks])
        self.vector_store.add_chunks(chunks, embeddings)

        record = DocumentRecord(
            doc_id=doc_id,
            filename=Path(filename).name,
            file_hash=file_hash,
            file_size_bytes=len(file_bytes),
            page_count=extraction.page_count,
            chunk_count=len(chunks),
            ocr_used=extraction.ocr_used,
            status="indexed",
            file_path=str(dest_path),
            uploaded_at=self.metadata_store.now_iso(),
        )
        self.metadata_store.add_document(record)

        return IngestResult(
            success=True,
            document=record,
            message=(
                f"Indexed '{record.filename}': {record.page_count} page(s), "
                f"{record.chunk_count} chunk(s)."
            ),
            warnings=extraction.warnings,
        )

    def remove_document(self, doc_id: str) -> bool:
        """Delete a PDF from vector store, metadata DB, and disk."""
        record = self.metadata_store.delete_document(doc_id)
        if not record:
            return False
        self.vector_store.remove_document(doc_id)
        file_path = Path(record.file_path)
        if file_path.exists():
            try:
                file_path.unlink()
            except OSError:
                pass
        return True

    def list_documents(self) -> List[DocumentRecord]:
        """Return all stored document records."""
        return self.metadata_store.list_documents()

    def has_indexed_documents(self) -> bool:
        """Return True if at least one indexed PDF has searchable chunks."""
        return self.vector_store.count() > 0

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        doc_ids: Optional[List[str]] = None,
        min_score: float = 0.12,
    ) -> List[RetrievedChunk]:
        """Embed query and retrieve ranked relevant chunks from FAISS."""
        if not query.strip() or self.vector_store.count() == 0:
            return []

        k = top_k or settings.default_top_k
        q_vec = self.embedding_service.embed_query(query)
        candidates = self.vector_store.search(
            q_vec,
            top_k=k,
            doc_ids_filter=doc_ids,
        )
        # Filter noise below threshold while keeping at least the top hit if > 0.05
        filtered = [c for c in candidates if c.score >= min_score]
        if not filtered and candidates and candidates[0].score >= 0.05:
            filtered = [candidates[0]]
        return sorted(filtered, key=lambda r: r.score, reverse=True)
