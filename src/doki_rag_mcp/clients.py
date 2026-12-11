from __future__ import annotations

import math
from typing import Protocol

import httpx

from doki_rag_mcp.config import RagMcpConfig, is_loopback_url
from doki_rag_mcp.errors import RagProjectionError
from doki_rag_mcp.models import EmbeddingIdentity


class EmbeddingClient(Protocol):
    def verify_model_digest(self, expected_digest: str) -> None: ...
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def _http(url: str, timeout: float, transport: httpx.BaseTransport | None) -> httpx.Client:
    return httpx.Client(timeout=timeout, trust_env=not is_loopback_url(url), transport=transport)


def _vector(raw: object) -> list[float]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("Embedding vector must be non-empty")
    values = [float(item) for item in raw]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Non-finite embedding value")
    return values


class OllamaEmbeddingClient:
    def __init__(
        self,
        base_url: str,
        model_name: str,
        timeout_seconds: float = 120,
        batch_size: int = 32,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.url, self.model, self.batch_size = base_url.rstrip("/"), model_name, batch_size
        self.http = _http(base_url, timeout_seconds, transport)

    def verify_model_digest(self, expected_digest: str) -> None:
        """Fail closed unless the installed model is the exact build recorded for the generation."""
        try:
            response = self.http.get(f"{self.url}/api/tags")
            response.raise_for_status()
            models = response.json()["models"]
            if not isinstance(models, list):
                raise ValueError("Invalid Ollama model list")
            names = {self.model, f"{self.model}:latest"}
            model = next((item for item in models if isinstance(item, dict) and item.get("name") in names), None)
        except Exception as exc:
            raise RagProjectionError("rag_embedding_unavailable", str(exc)) from exc
        if model is None:
            raise RagProjectionError("rag_embedding_unavailable", f"Ollama model {self.model!r} is not installed")
        if model.get("digest") != expected_digest:
            raise RagProjectionError("rag_embedding_changed", f"Ollama model {self.model!r} digest changed")

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        result: list[list[float]] = []
        try:
            for offset in range(0, len(texts), self.batch_size):
                batch = texts[offset : offset + self.batch_size]
                response = self.http.post(f"{self.url}/api/embed", json={"model": self.model, "input": batch})
                response.raise_for_status()
                vectors = response.json()["embeddings"]
                if not isinstance(vectors, list) or len(vectors) != len(batch):
                    raise ValueError("Invalid embedding count")
                result.extend(_vector(vector) for vector in vectors)
        except Exception as exc:
            raise RagProjectionError("rag_embedding_unavailable", str(exc)) from exc
        return result


def build_embedding_client(
    identity: EmbeddingIdentity, *, timeout_seconds: float, transport: httpx.BaseTransport | None = None
) -> EmbeddingClient:
    """Build the query embedding client from the identity recorded by the control plane (never from env)."""
    if (identity.provider.lower(), identity.model_type.lower()) != ("ollama", "ollama"):
        raise RagProjectionError("rag_embedding_unavailable", f"Unsupported embedding provider {identity.provider!r}")
    return OllamaEmbeddingClient(identity.base_url, identity.model_name, timeout_seconds, transport=transport)


class OpenAICompatibleChatClient:
    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key: str = "",
        timeout_seconds: float = 120,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.url, self.model = base_url.rstrip("/"), model_name
        self.http = _http(base_url, timeout_seconds, transport)
        if api_key.strip():
            self.http.headers["Authorization"] = f"Bearer {api_key}"

    def complete(
        self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2, max_tokens: int = 1024
    ) -> str:
        try:
            response = self.http.post(
                f"{self.url}/chat/completions",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("Chat content must be text")
            return content
        except Exception as exc:
            raise RagProjectionError("rag_llm_unavailable", str(exc)) from exc


def build_chat_client(
    config: RagMcpConfig, *, transport: httpx.BaseTransport | None = None
) -> OpenAICompatibleChatClient:
    return OpenAICompatibleChatClient(
        config.llm_base_url, config.llm_model_name, config.llm_api_key, config.llm_timeout_seconds, transport
    )
