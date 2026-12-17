"""Grounded system prompts and message builders for RAG, Web, URL, and Hybrid modes."""

from __future__ import annotations

from typing import Dict, List

from services.query_router import RouteMode

BASE_SYSTEM_PROMPT = """You are a rigorous AI Research Assistant.
Follow these strict rules:
1. Answer using ONLY the provided retrieved context and conversation history.
2. Never invent facts, numbers, URLs, filenames, or page numbers absent from the context.
3. If the provided context does not contain sufficient information to answer the question, state that clearly and explain what is missing.
4. Always provide verifiable inline citations matching the provided sources:
   - For PDF sources, cite as: [Filename, p. X]
   - For Web or extracted website sources, cite as: [Source Title](URL)
5. Be concise, well-structured, and accurate."""

MODE_INSTRUCTIONS = {
    RouteMode.DOCUMENT_RAG: (
        "\nMode: DOCUMENT RAG ONLY.\n"
        "Ground every claim in the retrieved PDF chunks below and cite [Filename, p. X]."
    ),
    RouteMode.WEB_SEARCH: (
        "\nMode: LIVE WEB SEARCH.\n"
        "Synthesize the live web search results below and cite sources with markdown links [Title](URL)."
    ),
    RouteMode.URL_EXTRACT: (
        "\nMode: WEBSITE EXTRACTION.\n"
        "Base your analysis and summary strictly on the extracted webpage content below and cite the page URL."
    ),
    RouteMode.HYBRID: (
        "\nMode: HYBRID (PDF + WEB/URL).\n"
        "Clearly distinguish findings from Uploaded PDF Documents (cite [Filename, p. X]) "
        "versus Live Web / Extracted Website Sources (cite [Title](URL)). Use separate subsections or clear labels when comparing them."
    ),
}


def build_chat_messages(
    user_query: str,
    context_text: str,
    mode: RouteMode,
    history: List[Dict[str, str]] | None = None,
) -> List[Dict[str, str]]:
    """Assemble system prompt, bounded chat history, context injection, and user prompt."""
    system_content = BASE_SYSTEM_PROMPT + MODE_INSTRUCTIONS.get(mode, "")
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_content}]

    if history:
        for turn in history[-8:]:
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                # Keep history turns compact to preserve context budget for retrieved evidence
                clipped = content[:1500] + ("..." if len(content) > 1500 else "")
                messages.append({"role": role, "content": clipped})

    if context_text.strip():
        user_payload = (
            f"RETRIEVED CONTEXT:\n{context_text}\n\n"
            f"USER QUESTION:\n{user_query}"
        )
    else:
        user_payload = (
            "RETRIEVED CONTEXT:\n[No relevant context was retrieved.]\n\n"
            f"USER QUESTION:\n{user_query}"
        )

    messages.append({"role": "user", "content": user_payload})
    return messages
