"""End-to-end Web-Enhanced RAG pipeline integrating routing, PDF, Tavily, URL, image, and LLM."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional

from core.context_builder import BuiltContext, ContextBuilder
from core.prompt_templates import build_chat_messages
from core.rag_pipeline import RAGPipeline
from database.chat_history import ChatHistoryStore, ChatMessage
from services.image_search import ImageResult, ImageSearchService
from services.llm_service import BaseLLMProvider, LLMServiceError, get_llm_provider
from services.query_router import QueryRouter, RouteDecision, RouteMode
from services.retrieval_service import RetrievalService
from services.tavily_search import TavilySearchService, WebSearchResult
from services.vector_store import RetrievedChunk
from services.website_extractor import ExtractedWebPage, WebsiteExtractor


@dataclass
class PipelineExecutionResult:
    """Complete structured output from running a research query."""

    query: str
    route: RouteDecision
    answer_stream: Optional[Iterator[str]] = None
    built_context: BuiltContext = field(default_factory=lambda: BuiltContext(context_text=""))
    image: Optional[ImageResult] = None
    warnings: List[str] = field(default_factory=list)
    error: str = ""
    full_answer: str = ""


class WebRAGPipeline:
    """Coordinates query routing, retrieval, image search, streaming LLM, and persistence."""

    def __init__(
        self,
        retrieval_service: Optional[RetrievalService] = None,
        tavily_service: Optional[TavilySearchService] = None,
        website_extractor: Optional[WebsiteExtractor] = None,
        image_service: Optional[ImageSearchService] = None,
        query_router: Optional[QueryRouter] = None,
        context_builder: Optional[ContextBuilder] = None,
        chat_store: Optional[ChatHistoryStore] = None,
    ) -> None:
        self.retrieval_service = retrieval_service or RetrievalService()
        self.rag_pipeline = RAGPipeline(self.retrieval_service)
        self.website_extractor = website_extractor or WebsiteExtractor()
        self.tavily_service = tavily_service or TavilySearchService(
            extractor=self.website_extractor
        )
        self.image_service = image_service or ImageSearchService()
        self.query_router = query_router or QueryRouter()
        self.context_builder = context_builder or ContextBuilder()
        self.chat_store = chat_store or ChatHistoryStore()

    def run_query(
        self,
        conversation_id: str,
        user_query: str,
        web_search_enabled: bool = True,
        top_k: int = 5,
        explicit_url: str = "",
        ollama_base_url: Optional[str] = None,
        ollama_model: Optional[str] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> PipelineExecutionResult:
        """Execute routing, retrieval, image lookup, and return a streaming LLM iterator."""

        def _status(msg: str) -> None:
            if status_callback:
                status_callback(msg)

        has_docs = self.retrieval_service.has_indexed_documents()
        conv = self.chat_store.get_conversation(conversation_id)
        prev_mode = ""
        if conv and conv.messages:
            for m in reversed(conv.messages):
                if m.role == "assistant" and m.route_mode:
                    prev_mode = m.route_mode
                    break

        probe_score = self.rag_pipeline.probe_relevance(user_query) if has_docs else 0.0
        route = self.query_router.route(
            query=user_query,
            has_documents=has_docs,
            web_search_enabled=web_search_enabled,
            explicit_url=explicit_url,
            previous_mode=prev_mode,
            doc_probe_score=probe_score,
        )

        # Persist user message immediately
        self.chat_store.append_message(
            conversation_id,
            ChatMessage(role="user", content=user_query),
        )

        warnings: List[str] = []
        pdf_chunks: List[RetrievedChunk] = []
        web_results: List[WebSearchResult] = []
        extracted_pages: List[ExtractedWebPage] = []

        # Edge case: Web search needed but disabled by user toggle and no docs
        if route.web_blocked_by_toggle and not route.use_documents and not route.use_url_extract:
            msg = (
                "Web search is currently disabled, and no PDF documents are indexed. "
                "Enable **Web Search** in the sidebar or upload a PDF document to answer this query."
            )
            self.chat_store.append_message(
                conversation_id,
                ChatMessage(
                    role="assistant",
                    content=msg,
                    route_mode=route.mode.value,
                    route_reason=route.reason,
                ),
            )
            return PipelineExecutionResult(
                query=user_query,
                route=route,
                full_answer=msg,
                warnings=[msg],
            )

        if route.web_blocked_by_toggle:
            warnings.append("Live web search was skipped because Web Search is disabled.")

        # 1. Document RAG Retrieval
        if route.use_documents:
            _status("Searching indexed PDF documents...")
            pdf_chunks = self.rag_pipeline.retrieve_context(user_query, top_k=top_k)
            if not pdf_chunks:
                warnings.append("No sufficiently relevant passages were found in the uploaded PDFs.")

        # 2. Direct URL Extraction
        if route.use_url_extract and route.urls:
            _status(f"Extracting webpage content from {route.urls[0]}...")
            extracted_pages = self.website_extractor.extract_many(route.urls, max_pages=3)
            for page in extracted_pages:
                if not page.success:
                    warnings.append(f"URL extraction failed ({page.url}): {page.error}")
                elif page.warnings:
                    warnings.extend(page.warnings)

        # 3. Live Tavily Web Search
        if route.use_web_search:
            _status("Searching the live web via Tavily...")
            search_resp = self.tavily_service.search(user_query, max_results=5)
            if search_resp.success:
                web_results = search_resp.results
                if not web_results:
                    warnings.append("Tavily web search returned no matching results.")
            else:
                warnings.append(f"Web search error: {search_resp.error}")

        # 4. Automatic Independent Image Retrieval (mandatory single most relevant image)
        _status("Finding the most relevant verified image...")
        page_title_hint = next((p.title for p in extracted_pages if p.success and p.title), "")
        image_result = self.image_service.find_primary_image(
            user_query=user_query,
            page_title=page_title_hint,
        )

        # 5. Build grounded context
        built = self.context_builder.build(
            pdf_chunks=pdf_chunks,
            web_results=web_results,
            extracted_pages=extracted_pages,
        )

        # If URL extraction failed completely and no other context exists, report clearly without hallucinating
        if route.mode == RouteMode.URL_EXTRACT and not built.context_text.strip():
            err_details = "; ".join(warnings) if warnings else "Could not extract content from the URL."
            answer_msg = f"Unable to extract content from the requested URL.\n\n**Reason:** {err_details}"
            self.chat_store.append_message(
                conversation_id,
                ChatMessage(
                    role="assistant",
                    content=answer_msg,
                    route_mode=route.mode.value,
                    route_reason=route.reason,
                    image=image_result.to_dict() if image_result else None,
                    error=err_details,
                ),
            )
            return PipelineExecutionResult(
                query=user_query,
                route=route,
                built_context=built,
                image=image_result,
                warnings=warnings,
                error=err_details,
                full_answer=answer_msg,
            )

        # 6. Prepare LLM messages with conversation history (excluding the just-appended user turn)
        history = self.chat_store.get_recent_history(conversation_id, max_turns=5)
        if history and history[-1]["role"] == "user" and history[-1]["content"] == user_query:
            history = history[:-1]

        messages = build_chat_messages(
            user_query=user_query,
            context_text=built.context_text,
            mode=route.mode,
            history=history,
        )

        provider = llm_provider or get_llm_provider(
            provider_name="ollama",
            base_url=ollama_base_url,
            model=ollama_model,
        )

        _status("Generating grounded response with Ollama...")

        def _streaming_wrapper() -> Iterator[str]:
            collected: List[str] = []
            try:
                for token in provider.stream_chat(messages):
                    collected.append(token)
                    yield token
                final_text = "".join(collected).strip()
                if not final_text:
                    final_text = "The LLM returned an empty response."
                self.chat_store.append_message(
                    conversation_id,
                    ChatMessage(
                        role="assistant",
                        content=final_text,
                        route_mode=route.mode.value,
                        route_reason=route.reason,
                        pdf_citations=built.pdf_citations,
                        web_sources=built.web_sources,
                        extracted_urls=built.extracted_urls,
                        image=image_result.to_dict() if image_result else None,
                        retrieved_chunks=built.retrieved_chunks,
                    ),
                )
            except LLMServiceError as exc:
                err_msg = str(exc)
                partial = "".join(collected).strip()
                fallback_msg = (
                    f"{partial}\n\n---\n**LLM Error:** {err_msg}"
                    if partial
                    else f"**LLM Unavailable:** {err_msg}"
                )
                self.chat_store.append_message(
                    conversation_id,
                    ChatMessage(
                        role="assistant",
                        content=fallback_msg,
                        route_mode=route.mode.value,
                        route_reason=route.reason,
                        pdf_citations=built.pdf_citations,
                        web_sources=built.web_sources,
                        extracted_urls=built.extracted_urls,
                        image=image_result.to_dict() if image_result else None,
                        retrieved_chunks=built.retrieved_chunks,
                        error=err_msg,
                    ),
                )
                if not partial:
                    yield fallback_msg
                else:
                    yield f"\n\n---\n**LLM Error:** {err_msg}"

        return PipelineExecutionResult(
            query=user_query,
            route=route,
            answer_stream=_streaming_wrapper(),
            built_context=built,
            image=image_result,
            warnings=warnings,
        )
