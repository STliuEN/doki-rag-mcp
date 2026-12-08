from __future__ import annotations

import math
from typing import Protocol

import httpx

from doki_rag_mcp.config import RagMcpConfig, is_loopback_url
from doki_rag_mcp.errors import RagProjectionError


class EmbeddingClient(Protocol):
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


class OpenAICompatibleEmbeddingClient:
    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key: str = "",
        timeout_seconds: float = 120,
        batch_size: int = 32,
        dimensions: int | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.url, self.model, self.batch_size, self.dimensions = (
            base_url.rstrip("/"),
            model_name,
            batch_size,
            dimensions,
        )
        self.http = _http(base_url, timeout_seconds, transport)
        if api_key.strip():
            self.http.headers["Authorization"] = f"Bearer {api_key}"

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        result: list[list[float]] = []
        try:
            for offset in range(0, len(texts), self.batch_size):
                batch = texts[offset : offset + self.batch_size]
                body: dict[str, object] = {"model": self.model, "input": batch}
                if self.dimensions is not None:
                    body["dimensions"] = self.dimensions
                response = self.http.post(f"{self.url}/embeddings", json=body)
                response.raise_for_status()
                data = response.json()["data"]
                if not isinstance(data, list) or len(data) != len(batch):
                    raise ValueError("Invalid embedding count")
                indexed: dict[int, list[float]] = {}
                for item in data:
                    index = item["index"]
                    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(batch):
                        raise ValueError("Invalid embedding index")
                    if index in indexed:
                        raise ValueError("Duplicate embedding index")
                    indexed[index] = _vector(item["embedding"])
                if len(indexed) != len(batch):
                    raise ValueError("Incomplete embedding indexes")
                result.extend(indexed[index] for index in range(len(batch)))
        except Exception as exc:
            raise RagProjectionError("rag_embedding_unavailable", str(exc)) from exc
        return result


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


def build_embedding_client(config: RagMcpConfig, *, transport: httpx.BaseTransport | None = None) -> EmbeddingClient:
    if config.embed_model_type == "OLLAMA":
        return OllamaEmbeddingClient(
            config.ollama_base_url,
            config.embed_model_name,
            config.embed_timeout_seconds,
            config.embed_batch_size,
            transport,
        )
    return OpenAICompatibleEmbeddingClient(
        config.embed_base_url,
        config.embed_model_name,
        config.embed_api_key,
        config.embed_timeout_seconds,
        config.embed_batch_size,
        config.embed_dimensions,
        transport,
    )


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
        config.llm_base_url, config.llm_model_name, config.llm_api_key, config.embed_timeout_seconds, transport
    )
