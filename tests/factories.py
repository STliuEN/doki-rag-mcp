"""Builders for control-plane projection records shared across tests."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from doki_rag_mcp.embedding_identity import embedding_fingerprint
from doki_rag_mcp.models import ArtifactSnapshot, EmbeddingConfigRecord, UserRagSnapshot

DIMENSION = 3
MODEL_NAME = "qwen3-embedding:0.6b"
BASE_URL = "http://127.0.0.1:11434"
MODEL_DIGEST = "f" * 64


def embedding_config(**overrides: Any) -> dict[str, Any]:
    """Embedding config in the exact shape Doki writes to rag_artifacts.embedding_config."""
    config: dict[str, Any] = {
        "provider": "ollama",
        "model_type": "ollama",
        "model_name": MODEL_NAME,
        "base_url": BASE_URL,
        "model_digest": MODEL_DIGEST,
        "dimension": DIMENSION,
        "normalization": "provider_default",
        "preprocessing": "e5-text-v1",
    }
    config.update(overrides)
    return config


def user_embedding_row(**overrides: Any) -> EmbeddingConfigRecord:
    values: dict[str, Any] = {
        "provider": "ollama", "model_type": "ollama", "model_name": MODEL_NAME, "base_url": BASE_URL,
    }
    values.update(overrides)
    return EmbeddingConfigRecord(**values)


def make_artifact(
    kind: str,
    *,
    chunk_count: int = 2,
    config: dict[str, Any] | None = None,
    fingerprint: str | None = None,
    receipt: dict[str, Any] | None = None,
) -> ArtifactSnapshot:
    config = embedding_config() if config is None else config
    return ArtifactSnapshot(
        index_kind=kind,
        generation_id=str(uuid4()),
        generation_seq=1,
        head_revision=1,
        collection_name=f"{kind}-collection",
        manifest_digest="manifest",
        embedding_fingerprint=fingerprint or embedding_fingerprint(config),
        embedding_config=config,
        receipt={"dimension": config.get("dimension"), "embedding_config": config} if receipt is None else receipt,
        chunk_count=chunk_count,
    )


def make_snapshot(
    owner: str,
    *,
    chunk_count: int = 2,
    knowledge: ArtifactSnapshot | None = None,
    notes: ArtifactSnapshot | None = None,
    db_embedding_config: EmbeddingConfigRecord | None = None,
) -> UserRagSnapshot:
    return UserRagSnapshot(
        owner_id=owner,
        status="ready",
        revision=1,
        query_revision=1,
        source_digest="digest",
        artifacts={
            "knowledge": knowledge or make_artifact("knowledge", chunk_count=chunk_count),
            "notes": notes or make_artifact("notes", chunk_count=chunk_count),
        },
        db_embedding_config=db_embedding_config,
    )
