"""Immutable runtime configuration loaded strictly from environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse
from uuid import UUID

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

from doki_rag_mcp.errors import RagProjectionError

LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    normalized = host.strip().lower().strip("[]")
    return normalized in LOOPBACK_HOSTS


def is_loopback_url(url: str | None) -> bool:
    if not url:
        return False
    parsed = urlparse(url.strip())
    return is_loopback_host(parsed.hostname)


def _optional_int(raw: str | None) -> int | None:
    if raw is None or not str(raw).strip():
        return None
    return int(str(raw).strip())


class RagMcpConfig(BaseModel):
    """Immutable configuration for doki-rag-mcp."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    owner_id: str = ""
    mysql_host: str = "127.0.0.1"
    mysql_port: int = Field(default=18010, ge=1, le=65535)
    mysql_user: str = "root"
    mysql_password: str = ""
    mysql_database: str = "doki_assistant"
    chroma_persist_directory: str = ""

    embed_model_type: Literal["OPENAI_COMPATIBLE", "OLLAMA", "ALIYUN"] = "OPENAI_COMPATIBLE"
    embed_base_url: str = "http://127.0.0.1:8088/v1"
    embed_api_key: str = ""
    embed_model_name: str = "Qwen3-Embedding-0.6B"
    embed_timeout_seconds: float = Field(default=120.0, gt=0.0)
    embed_batch_size: int = Field(default=32, ge=1, le=512)
    embed_dimensions: int | None = Field(default=None, ge=1)
    ollama_base_url: str = "http://127.0.0.1:11434"

    llm_type: Literal["OPENAI_COMPATIBLE", "OLLAMA"] = "OPENAI_COMPATIBLE"
    llm_base_url: str = "http://127.0.0.1:8088/v1"
    llm_api_key: str = ""
    llm_model_name: str = "Qwen4-35B-A3B"

    reranker_model_path: str = ""

    transport: Literal["stdio", "streamable-http"] = "stdio"
    http_host: str = "127.0.0.1"
    http_port: int = Field(default=18090, ge=1, le=65535)

    @field_validator("owner_id")
    @classmethod
    def _validate_owner_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            return ""
        try:
            canonical = str(UUID(stripped))
        except ValueError as exc:
            raise ValueError("DOKI_RAG_OWNER_ID must be a canonical UUID") from exc
        if canonical != stripped:
            raise ValueError("DOKI_RAG_OWNER_ID must be a canonical lowercase UUID")
        return stripped

    @field_validator("embed_model_type", mode="before")
    @classmethod
    def _normalize_embed_type(cls, value: str) -> str:
        return str(value).strip().upper()

    @field_validator("llm_type", mode="before")
    @classmethod
    def _normalize_llm_type(cls, value: str) -> str:
        return str(value).strip().upper()

    @field_validator("transport", mode="before")
    @classmethod
    def _normalize_transport(cls, value: str) -> str:
        return str(value).strip().lower()

    def require_owner_id(self) -> str:
        if not self.owner_id:
            raise RagProjectionError("rag_owner_missing", "DOKI_RAG_OWNER_ID is not configured")
        return self.owner_id

    def require_chroma_path(self) -> Path:
        raw = self.chroma_persist_directory.strip()
        if not raw:
            raise RagProjectionError("chroma_path_required", "DOKI_CHROMA_PERSIST_DIRECTORY is not configured")
        return Path(raw).resolve()

    def public_embedding_summary(self) -> dict[str, object]:
        """Return redacted embedding config safe for rag_status output."""
        raw_url = self.ollama_base_url if self.embed_model_type == "OLLAMA" else self.embed_base_url
        parsed = urlparse(raw_url.strip())
        safe_url = (
            f"{parsed.scheme}://{parsed.hostname}"
            f"{f':{parsed.port}' if parsed.port is not None else ''}{parsed.path}"
            if parsed.scheme and parsed.hostname
            else raw_url
        )
        return {
            "model_type": self.embed_model_type,
            "model_name": self.embed_model_name,
            "base_url": safe_url,
            "loopback": is_loopback_url(raw_url),
            "dimensions": self.embed_dimensions,
            "timeout_seconds": self.embed_timeout_seconds,
            "batch_size": self.embed_batch_size,
            "api_key_configured": bool(self.embed_api_key.strip()),
        }

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        load_dotenv_file: bool = True,
    ) -> RagMcpConfig:
        if env is None and load_dotenv_file:
            load_dotenv(override=False)
        source: Mapping[str, str] = os.environ if env is None else env
        return cls(
            owner_id=source.get("DOKI_RAG_OWNER_ID", ""),
            mysql_host=source.get("MYSQL_HOST", "127.0.0.1"),
            mysql_port=int(source.get("MYSQL_PORT", "18010")),
            mysql_user=source.get("MYSQL_USER", "root"),
            mysql_password=source.get("MYSQL_PASSWORD", ""),
            mysql_database=source.get("MYSQL_DATABASE", "doki_assistant"),
            chroma_persist_directory=source.get("DOKI_CHROMA_PERSIST_DIRECTORY", ""),
            embed_model_type=source.get("EMBED_MODEL_TYPE", "OPENAI_COMPATIBLE"),  # type: ignore[arg-type]
            embed_base_url=source.get("OPENAI_COMPATIBLE_EMBED_BASE_URL", "http://127.0.0.1:8088/v1"),
            embed_api_key=source.get("OPENAI_COMPATIBLE_EMBED_API_KEY", ""),
            embed_model_name=source.get("OPENAI_COMPATIBLE_EMBED_MODEL_NAME", "Qwen3-Embedding-0.6B"),
            embed_timeout_seconds=float(source.get("OPENAI_COMPATIBLE_EMBED_TIMEOUT_SECONDS", "120")),
            embed_batch_size=int(source.get("OPENAI_COMPATIBLE_EMBED_BATCH_SIZE", "32")),
            embed_dimensions=_optional_int(source.get("OPENAI_COMPATIBLE_EMBED_DIMENSIONS")),
            ollama_base_url=source.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            llm_type=source.get("LLM_TYPE", "OPENAI_COMPATIBLE"),  # type: ignore[arg-type]
            llm_base_url=source.get("OPENAI_COMPATIBLE_BASE_URL", "http://127.0.0.1:8088/v1"),
            llm_api_key=source.get("OPENAI_COMPATIBLE_API_KEY", ""),
            llm_model_name=source.get("OPENAI_COMPATIBLE_MODEL_NAME", "Qwen4-35B-A3B"),
            reranker_model_path=source.get("RERANKER_MODEL_PATH", ""),
            transport=source.get("DOKI_RAG_TRANSPORT", "stdio"),  # type: ignore[arg-type]
            http_host=source.get("DOKI_RAG_HTTP_HOST", "127.0.0.1"),
            http_port=int(source.get("DOKI_RAG_HTTP_PORT", "18090")),
        )
