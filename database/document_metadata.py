"""Persistent metadata store for indexed PDF documents using SQLite."""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from config.settings import settings


@dataclass
class DocumentRecord:
    """Metadata describing an uploaded and indexed PDF document."""

    doc_id: str
    filename: str
    file_hash: str
    file_size_bytes: int
    page_count: int
    chunk_count: int
    ocr_used: bool
    status: str
    file_path: str
    uploaded_at: str
    error_message: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class DocumentMetadataStore:
    """SQLite-backed store for uploaded PDF metadata and deduplication."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or (settings.vector_store_dir / "documents.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_hash TEXT NOT NULL UNIQUE,
                    file_size_bytes INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    ocr_used INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    error_message TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.commit()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            doc_id=row["doc_id"],
            filename=row["filename"],
            file_hash=row["file_hash"],
            file_size_bytes=row["file_size_bytes"],
            page_count=row["page_count"],
            chunk_count=row["chunk_count"],
            ocr_used=bool(row["ocr_used"]),
            status=row["status"],
            file_path=row["file_path"],
            uploaded_at=row["uploaded_at"],
            error_message=row["error_message"] or "",
        )

    def add_document(self, record: DocumentRecord) -> None:
        """Insert or update a document record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, filename, file_hash, file_size_bytes, page_count,
                    chunk_count, ocr_used, status, file_path, uploaded_at, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    filename=excluded.filename,
                    file_hash=excluded.file_hash,
                    file_size_bytes=excluded.file_size_bytes,
                    page_count=excluded.page_count,
                    chunk_count=excluded.chunk_count,
                    ocr_used=excluded.ocr_used,
                    status=excluded.status,
                    file_path=excluded.file_path,
                    uploaded_at=excluded.uploaded_at,
                    error_message=excluded.error_message
                """,
                (
                    record.doc_id,
                    record.filename,
                    record.file_hash,
                    record.file_size_bytes,
                    record.page_count,
                    record.chunk_count,
                    int(record.ocr_used),
                    record.status,
                    record.file_path,
                    record.uploaded_at,
                    record.error_message,
                ),
            )
            conn.commit()

    def get_by_hash(self, file_hash: str) -> Optional[DocumentRecord]:
        """Look up a document by its SHA-256 content hash."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ?", (file_hash,)
            ).fetchone()
            return self._row_to_record(row) if row else None

    def get_by_id(self, doc_id: str) -> Optional[DocumentRecord]:
        """Look up a document by its unique ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            return self._row_to_record(row) if row else None

    def list_documents(self) -> List[DocumentRecord]:
        """Return all persisted documents ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY uploaded_at DESC"
            ).fetchall()
            return [self._row_to_record(row) for row in rows]

    def delete_document(self, doc_id: str) -> Optional[DocumentRecord]:
        """Delete a document record and return the removed record if found."""
        existing = self.get_by_id(doc_id)
        if not existing:
            return None
        with self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.commit()
        return existing

    @staticmethod
    def now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()
