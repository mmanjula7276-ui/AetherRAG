"""Traditional Document RAG pipeline for PDF retrieval and grounded answering."""

from __future__ import annotations

from typing import List, Optional

from services.retrieval_service import RetrievalService
from services.vector_store import RetrievedChunk


class RAGPipeline:
    """Handles semantic retrieval against indexed PDF documents."""

    def __init__(self, retrieval_service: Optional[RetrievalService] = None) -> None:
        self.retrieval_service = retrieval_service or RetrievalService()

    def retrieve_context(
        self,
        query: str,
        top_k: int = 5,
        doc_ids: Optional[List[str]] = None,
    ) -> List[RetrievedChunk]:
        """Retrieve ranked PDF chunks for a user query."""
        return self.retrieval_service.retrieve(query=query, top_k=top_k, doc_ids=doc_ids)

    def probe_relevance(self, query: str) -> float:
        """Return top similarity score in the PDF index for routing decisions."""
        hits = self.retrieval_service.retrieve(query=query, top_k=1, min_score=0.0)
        return hits[0].score if hits else 0.0
