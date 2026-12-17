"""Pytest session configuration ensuring clean DLL initialization on Windows."""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy  # noqa: E402,F401
import faiss  # noqa: E402,F401
