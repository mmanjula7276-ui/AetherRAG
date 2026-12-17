"""Persistent JSON-based conversation and message history store."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import settings


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ChatMessage:
    """Single user or assistant message with optional RAG artifacts."""

    role: str  # "user" | "assistant"
    content: str
    timestamp: str = field(default_factory=_now_iso)
    route_mode: str = ""
    route_reason: str = ""
    pdf_citations: List[Dict[str, Any]] = field(default_factory=list)
    web_sources: List[Dict[str, Any]] = field(default_factory=list)
    extracted_urls: List[Dict[str, Any]] = field(default_factory=list)
    image: Optional[Dict[str, Any]] = None
    retrieved_chunks: List[Dict[str, Any]] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChatMessage":
        return cls(
            role=data.get("role", "assistant"),
            content=data.get("content", ""),
            timestamp=data.get("timestamp", _now_iso()),
            route_mode=data.get("route_mode", ""),
            route_reason=data.get("route_reason", ""),
            pdf_citations=data.get("pdf_citations", []),
            web_sources=data.get("web_sources", []),
            extracted_urls=data.get("extracted_urls", []),
            image=data.get("image"),
            retrieved_chunks=data.get("retrieved_chunks", []),
            error=data.get("error", ""),
        )


@dataclass
class Conversation:
    """A persistent conversation thread."""

    conversation_id: str
    title: str
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)
    messages: List[ChatMessage] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "messages": [m.to_dict() for m in self.messages],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Conversation":
        return cls(
            conversation_id=data["conversation_id"],
            title=data.get("title", "New Research"),
            created_at=data.get("created_at", _now_iso()),
            updated_at=data.get("updated_at", _now_iso()),
            messages=[ChatMessage.from_dict(m) for m in data.get("messages", [])],
        )


class ChatHistoryStore:
    """File-backed persistent conversation manager."""

    def __init__(self, conversations_dir: Optional[Path] = None) -> None:
        self.conversations_dir = conversations_dir or settings.conversations_dir
        self.conversations_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, conversation_id: str) -> Path:
        safe_id = "".join(c for c in conversation_id if c.isalnum() or c in ("-", "_"))
        return self.conversations_dir / f"{safe_id}.json"

    def _save(self, conversation: Conversation) -> None:
        path = self._path_for(conversation.conversation_id)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(conversation.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_path.replace(path)

    def create_conversation(self, title: str = "New Research") -> Conversation:
        """Create and persist a new empty conversation."""
        conv = Conversation(
            conversation_id=str(uuid.uuid4())[:12],
            title=title,
        )
        self._save(conv)
        return conv

    def get_conversation(self, conversation_id: str) -> Optional[Conversation]:
        """Load a conversation by ID, or return None if missing or corrupt."""
        path = self._path_for(conversation_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return Conversation.from_dict(data)
        except (json.JSONDecodeError, KeyError, OSError):
            return None

    def list_conversations(self) -> List[Conversation]:
        """List all persisted conversations ordered by most recently updated."""
        items: List[Conversation] = []
        for path in self.conversations_dir.glob("*.json"):
            if path.name.endswith(".tmp"):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                items.append(Conversation.from_dict(data))
            except (json.JSONDecodeError, KeyError, OSError):
                continue
        items.sort(key=lambda c: c.updated_at, reverse=True)
        return items

    def append_message(self, conversation_id: str, message: ChatMessage) -> Conversation:
        """Append a message to a conversation, auto-updating title from first user prompt."""
        conv = self.get_conversation(conversation_id)
        if conv is None:
            conv = self.create_conversation()
        if (
            message.role == "user"
            and conv.title in ("New Research", "Untitled Conversation", "")
            and not conv.messages
        ):
            cleaned = " ".join(message.content.strip().split())
            conv.title = (cleaned[:48] + "...") if len(cleaned) > 48 else (cleaned or "New Research")
        conv.messages.append(message)
        conv.updated_at = _now_iso()
        self._save(conv)
        return conv

    def clear_conversation(self, conversation_id: str) -> Optional[Conversation]:
        """Clear all messages in a conversation while keeping the thread."""
        conv = self.get_conversation(conversation_id)
        if conv is None:
            return None
        conv.messages = []
        conv.title = "New Research"
        conv.updated_at = _now_iso()
        self._save(conv)
        return conv

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation file permanently."""
        path = self._path_for(conversation_id)
        if path.exists():
            path.unlink()
            return True
        return False

    def get_recent_history(
        self, conversation_id: str, max_turns: int = 6
    ) -> List[Dict[str, str]]:
        """Return recent user/assistant turns formatted for LLM chat history."""
        conv = self.get_conversation(conversation_id)
        if not conv:
            return []
        turns = [
            {"role": m.role, "content": m.content}
            for m in conv.messages
            if m.role in ("user", "assistant") and m.content.strip()
        ]
        return turns[-(max_turns * 2) :]
