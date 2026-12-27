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


def redact_url(url: str) -> str:
    """Drop credentials, query, and fragment so a URL is safe to report in rag_status."""
    parsed = urlparse(url.strip())
    if not parsed.scheme or not parsed.hostname:
        return ""
    port = f":{parsed.port}" if parsed.port is not None else ""
    return f"{parsed.scheme}://{parsed.hostname}{port}{parsed.path}"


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

    # Query embedding provider/model/base URL come from rag_artifacts.embedding_config, never from env.
    embed_timeout_seconds: float = Field(default=120.0, gt=0.0)

    llm_type: Literal["OPENAI_COMPATIBLE", "OLLAMA"] = "OPENAI_COMPATIBLE"
    llm_base_url: str = "http://127.0.0.1:8088/v1"
    llm_api_key: str = ""
    llm_model_name: str = "Qwen4-35B-A3B"
    llm_timeout_seconds: float = Field(default=120.0, gt=0.0)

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
            embed_timeout_seconds=float(source.get("DOKI_RAG_EMBED_TIMEOUT_SECONDS", "120")),
            llm_type=source.get("LLM_TYPE", "OPENAI_COMPATIBLE"),  # type: ignore[arg-type]
            llm_base_url=source.get("OPENAI_COMPATIBLE_BASE_URL", "http://127.0.0.1:8088/v1"),
            llm_api_key=source.get("OPENAI_COMPATIBLE_API_KEY", ""),
            llm_model_name=source.get("OPENAI_COMPATIBLE_MODEL_NAME", "Qwen4-35B-A3B"),
            llm_timeout_seconds=float(source.get("OPENAI_COMPATIBLE_TIMEOUT_SECONDS", "120")),
            reranker_model_path=source.get("RERANKER_MODEL_PATH", ""),
            transport=source.get("DOKI_RAG_TRANSPORT", "stdio"),  # type: ignore[arg-type]
            http_host=source.get("DOKI_RAG_HTTP_HOST", "127.0.0.1"),
            http_port=int(source.get("DOKI_RAG_HTTP_PORT", "18090")),
        )
