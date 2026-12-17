"""Local Sentence Transformers embedding service with model caching."""

from __future__ import annotations

import threading
from typing import Dict, List, Optional

import numpy as np

from config.settings import settings

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: Dict[str, object] = {}


class EmbeddingService:
    """Generates L2-normalized dense embeddings locally using Sentence Transformers."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or settings.embedding_model

    def _get_model(self):
        with _MODEL_LOCK:
            if self.model_name not in _MODEL_CACHE:
                from sentence_transformers import SentenceTransformer

                try:
                    _MODEL_CACHE[self.model_name] = SentenceTransformer(
                        self.model_name,
                        local_files_only=True,
                    )
                except Exception:
                    _MODEL_CACHE[self.model_name] = SentenceTransformer(self.model_name)
            return _MODEL_CACHE[self.model_name]

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Encode a list of passages into normalized float32 embeddings."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a normalized float32 vector."""
        model = self._get_model()
        vector = model.encode(
            [query],
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vector, dtype=np.float32)
