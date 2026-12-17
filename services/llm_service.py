"""Provider-agnostic LLM service with Ollama streaming implementation."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Dict, Iterator, List, Optional, Tuple

import requests

from config.settings import settings


class LLMServiceError(RuntimeError):
    """Raised when the configured LLM backend fails or is unreachable."""


class BaseLLMProvider(ABC):
    """Abstract interface allowing future non-Ollama LLM providers."""

    @abstractmethod
    def check_health(self) -> Tuple[bool, str]:
        """Verify connectivity and model availability."""

    @abstractmethod
    def list_models(self) -> List[str]:
        """List available models from the provider."""

    @abstractmethod
    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
    ) -> Iterator[str]:
        """Stream assistant response tokens."""

    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
    ) -> str:
        """Non-streaming convenience wrapper."""
        return "".join(self.stream_chat(messages, temperature=temperature))


class OllamaLLMProvider(BaseLLMProvider):
    """Local Ollama chat completion provider using /api/chat streaming."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> None:
        self.base_url = (base_url or settings.ollama_base_url).strip().rstrip("/")
        self.model = (model or settings.ollama_model).strip()
        self.timeout = timeout or settings.ollama_timeout

    def check_health(self) -> Tuple[bool, str]:
        """Check if Ollama server is reachable and whether the selected model is available."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=2)
            if resp.status_code != 200:
                return False, f"Ollama returned HTTP {resp.status_code} at {self.base_url}."
            models = [m.get("name", "") for m in (resp.json().get("models") or [])]
            if not models:
                return (
                    False,
                    f"Ollama is running at {self.base_url}, but no models are installed. "
                    f"Run `ollama pull {self.model}`.",
                )
            # Match exact tag or base name (e.g., llama3.2 matches llama3.2:latest)
            available = any(
                m == self.model or m.split(":")[0] == self.model.split(":")[0]
                for m in models
            )
            if not available:
                return (
                    False,
                    f"Model '{self.model}' is not installed in Ollama. "
                    f"Available: {', '.join(models[:6])}. Run `ollama pull {self.model}`.",
                )
            return True, f"Connected ({self.model})"
        except requests.ConnectionError:
            return (
                False,
                f"Cannot connect to Ollama at {self.base_url}. Ensure Ollama is installed and running (`ollama serve`).",
            )
        except requests.Timeout:
            return False, f"Timed out connecting to Ollama at {self.base_url}."
        except Exception as exc:
            return False, f"Ollama health check error: {exc}"

    def list_models(self) -> List[str]:
        """Fetch installed Ollama model tags."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=2)
            if resp.status_code != 200:
                return []
            models = [m.get("name", "").strip() for m in (resp.json().get("models") or [])]
            return [m for m in models if m]
        except Exception:
            return []

    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
    ) -> Iterator[str]:
        """Stream response chunks from Ollama /api/chat."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature,
            },
        }

        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                stream=True,
                timeout=(8, self.timeout),
            )
        except requests.ConnectionError as exc:
            raise LLMServiceError(
                f"Ollama is unreachable at {self.base_url}. Start Ollama (`ollama serve`) and try again."
            ) from exc
        except requests.Timeout as exc:
            raise LLMServiceError(
                f"Ollama timed out after {self.timeout}s while generating a response."
            ) from exc
        except requests.RequestException as exc:
            raise LLMServiceError(f"Error communicating with Ollama: {exc}") from exc

        if resp.status_code == 404:
            resp.close()
            raise LLMServiceError(
                f"Ollama model '{self.model}' was not found. Pull it with `ollama pull {self.model}` "
                "or select an installed model in the sidebar."
            )
        if resp.status_code >= 400:
            err_text = resp.text[:300]
            resp.close()
            raise LLMServiceError(
                f"Ollama returned HTTP {resp.status_code}: {err_text}"
            )

        try:
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "error" in data and data["error"]:
                    raise LLMServiceError(f"Ollama error: {data['error']}")
                token = (data.get("message") or {}).get("content") or ""
                if token:
                    yield token
                if data.get("done"):
                    break
        finally:
            resp.close()


def get_llm_provider(
    provider_name: str = "ollama",
    base_url: Optional[str] = None,
    model: Optional[str] = None,
) -> BaseLLMProvider:
    """Factory returning the configured LLM provider."""
    if provider_name.lower() == "ollama":
        return OllamaLLMProvider(base_url=base_url, model=model)
    raise ValueError(f"Unsupported LLM provider: {provider_name}")
