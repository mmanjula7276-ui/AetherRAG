"""Persistent FAISS vector store with document add, delete, and similarity search."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import faiss
import numpy as np

from config.settings import settings
from services.pdf_processor import DocumentChunk


@dataclass
class RetrievedChunk:
    """A retrieved document chunk paired with its similarity score."""

    chunk: DocumentChunk
    score: float

    def to_dict(self) -> dict:
        data = self.chunk.to_dict()
        data["score"] = round(float(self.score), 4)
        return data


class FAISSVectorStore:
    """Persistent cosine-similarity FAISS index backed by JSON chunk metadata."""

    def __init__(self, store_dir: Optional[Path] = None) -> None:
        self.store_dir = store_dir or settings.vector_store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.store_dir / "index.faiss"
        self.chunks_path = self.store_dir / "chunks.json"
        self._lock = threading.RLock()
        self._index: Optional[faiss.IndexFlatIP] = None
        self._chunks: List[DocumentChunk] = []
        self._load()

    def _load(self) -> None:
        with self._lock:
            if self.index_path.exists() and self.chunks_path.exists():
                try:
                    self._index = faiss.read_index(str(self.index_path))
                    raw = json.loads(self.chunks_path.read_text(encoding="utf-8"))
                    self._chunks = [DocumentChunk.from_dict(item) for item in raw]
                    if self._index.ntotal != len(self._chunks):
                        # Reset inconsistent state safely
                        self._index = None
                        self._chunks = []
                except Exception:
                    self._index = None
                    self._chunks = []
            else:
                self._index = None
                self._chunks = []

    def _persist(self) -> None:
        with self._lock:
            if self._index is not None and self._chunks:
                faiss.write_index(self._index, str(self.index_path))
                tmp_path = self.chunks_path.with_suffix(".json.tmp")
                tmp_path.write_text(
                    json.dumps(
                        [c.to_dict() for c in self._chunks],
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                tmp_path.replace(self.chunks_path)
            else:
                if self.index_path.exists():
                    self.index_path.unlink()
                if self.chunks_path.exists():
                    self.chunks_path.unlink()

    def add_chunks(self, chunks: List[DocumentChunk], embeddings: np.ndarray) -> None:
        """Add document chunks and their L2-normalized embeddings to the index."""
        if not chunks or embeddings.size == 0:
            return
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("Chunks count must match embeddings row count.")

        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        with self._lock:
            dim = vectors.shape[1]
            if self._index is None:
                self._index = faiss.IndexFlatIP(dim)
            elif self._index.d != dim:
                raise ValueError(
                    f"Embedding dimension mismatch: index has {self._index.d}, got {dim}."
                )
            self._index.add(vectors)
            self._chunks.extend(chunks)
            self._persist()

    def remove_document(self, doc_id: str) -> int:
        """Remove all chunks belonging to doc_id and rebuild the FAISS index cleanly."""
        with self._lock:
            if not self._chunks or self._index is None:
                return 0

            keep_indices: List[int] = []
            keep_chunks: List[DocumentChunk] = []
            removed = 0

            for idx, chunk in enumerate(self._chunks):
                if chunk.doc_id == doc_id:
                    removed += 1
                else:
                    keep_indices.append(idx)
                    keep_chunks.append(chunk)

            if removed == 0:
                return 0

            if not keep_chunks:
                self._index = None
                self._chunks = []
                self._persist()
                return removed

            dim = self._index.d
            kept_vectors = np.vstack(
                [self._index.reconstruct(i) for i in keep_indices]
            ).astype(np.float32)
            new_index = faiss.IndexFlatIP(dim)
            new_index.add(kept_vectors)

            self._index = new_index
            self._chunks = keep_chunks
            self._persist()
            return removed

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        doc_ids_filter: Optional[List[str]] = None,
    ) -> List[RetrievedChunk]:
        """Search for the top-K most similar chunks."""
        with self._lock:
            if self._index is None or not self._chunks or self._index.ntotal == 0:
                return []

            q_vec = np.asarray(query_embedding, dtype=np.float32)
            if q_vec.ndim == 1:
                q_vec = q_vec.reshape(1, -1)

            # Over-fetch if filtering by specific document IDs
            fetch_k = min(
                self._index.ntotal,
                max(top_k * 4, top_k) if doc_ids_filter else top_k,
            )
            scores, indices = self._index.search(q_vec, fetch_k)

            allowed = set(doc_ids_filter) if doc_ids_filter else None
            results: List[RetrievedChunk] = []

            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self._chunks):
                    continue
                chunk = self._chunks[idx]
                if allowed is not None and chunk.doc_id not in allowed:
                    continue
                results.append(RetrievedChunk(chunk=chunk, score=float(score)))
                if len(results) >= top_k:
                    break

            return results

    def count(self) -> int:
        """Total number of indexed chunks."""
        with self._lock:
            return len(self._chunks)

    def clear(self) -> None:
        """Remove all vectors and chunk metadata."""
        with self._lock:
            self._index = None
            self._chunks = []
            self._persist()
