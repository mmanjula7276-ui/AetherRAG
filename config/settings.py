"""Centralized application settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class AppSettings:
    """Immutable application configuration."""

    # Paths
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    uploads_dir: Path = BASE_DIR / "data" / "uploads"
    vector_store_dir: Path = BASE_DIR / "data" / "vector_store"
    conversations_dir: Path = BASE_DIR / "data" / "conversations"

    # API Keys (kept strictly in environment / server memory, never exposed in UI)
    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "").strip()
    unsplash_access_key: str = os.getenv("UNSPLASH_ACCESS_KEY", "").strip()
    pexels_api_key: str = os.getenv("PEXELS_API_KEY", "").strip()

    # Ollama LLM configuration (single source of truth)
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2").strip()
    ollama_timeout: int = _get_int("OLLAMA_TIMEOUT", 120)

    # Embeddings & Chunking
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
    chunk_size: int = _get_int("CHUNK_SIZE", 800)
    chunk_overlap: int = _get_int("CHUNK_OVERLAP", 150)
    default_top_k: int = _get_int("TOP_K", 5)
    max_context_chars: int = _get_int("MAX_CONTEXT_CHARS", 14000)

    # Security & Request Limits
    max_upload_mb: int = _get_int("MAX_UPLOAD_MB", 25)
    request_timeout: int = _get_int("REQUEST_TIMEOUT", 15)
    max_extracted_chars: int = _get_int("MAX_EXTRACTED_CHARS", 24000)
    max_search_results: int = _get_int("MAX_SEARCH_RESULTS", 5)
    cache_ttl_seconds: int = _get_int("CACHE_TTL_SECONDS", 300)

    def ensure_directories(self) -> None:
        """Create required runtime data directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.uploads_dir,
            self.vector_store_dir,
            self.conversations_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


settings = AppSettings()
settings.ensure_directories()
