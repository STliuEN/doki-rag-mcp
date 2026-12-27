"""Resolve the query embedding identity strictly from control-plane records.

Implements the offline part of contracts/rag_projection_storage_v1.json ``query_embedding.read_side_checks``.
The live Ollama digest check and the query vector length check run in the retrieval service.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from doki_rag_mcp.errors import RagProjectionError
from doki_rag_mcp.models import EmbeddingIdentity, UserRagSnapshot

EMBEDDING_CONFIG_KEYS: frozenset[str] = frozenset(EmbeddingIdentity.model_fields)
SUPPORTED_VALUES: dict[str, frozenset[str]] = {
    "provider": frozenset({"ollama"}),
    "model_type": frozenset({"ollama"}),
    "normalization": frozenset({"provider_default"}),
    "preprocessing": frozenset({"e5-text-v1"}),
}
CASE_INSENSITIVE_FIELDS: frozenset[str] = frozenset({"provider", "model_type"})
DRIFT_FIELDS: tuple[str, ...] = ("provider", "model_type", "model_name", "base_url")


def embedding_fingerprint(embedding_config: Mapping[str, Any]) -> str:
    canonical = json.dumps(embedding_config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def resolve_embedding_identity(snapshot: UserRagSnapshot) -> EmbeddingIdentity:
    artifacts = list(snapshot.artifacts.values())
    if not artifacts:
        raise RagProjectionError("rag_artifact_missing", "No active artifacts")

    fingerprints = set()
    for artifact in artifacts:
        fingerprint = embedding_fingerprint(artifact.embedding_config)
        if fingerprint != artifact.embedding_fingerprint:
            raise RagProjectionError(
                "rag_embedding_changed",
                f"{artifact.index_kind} embedding_config does not match rag_generations.embedding_fingerprint",
            )
        fingerprints.add(fingerprint)
    if len(fingerprints) != 1:
        raise RagProjectionError("rag_embedding_changed", "knowledge and notes use different embedding configs")

    config = artifacts[0].embedding_config
    if set(config) != EMBEDDING_CONFIG_KEYS:
        raise RagProjectionError("rag_config_invalid", "embedding_config keys do not match the contract")
    try:
        identity = EmbeddingIdentity.model_validate(config)
    except ValidationError as exc:
        raise RagProjectionError("rag_config_invalid", "embedding_config values do not match the contract") from exc

    for field, supported in SUPPORTED_VALUES.items():
        value = getattr(identity, field)
        if (value.lower() if field in CASE_INSENSITIVE_FIELDS else value) not in supported:
            raise RagProjectionError("rag_embedding_unavailable", f"Unsupported embedding {field}: {value!r}")

    for artifact in artifacts:
        dimension = artifact.receipt.get("dimension")
        if not _is_positive_int(dimension):
            raise RagProjectionError("rag_artifact_missing", f"{artifact.index_kind} receipt has no dimension")
        if dimension != identity.dimension:
            raise RagProjectionError("rag_embedding_dimension_mismatch", f"{artifact.index_kind} receipt dimension")
        if "embedding_config" in artifact.receipt and artifact.receipt["embedding_config"] != config:
            raise RagProjectionError("rag_embedding_changed", f"{artifact.index_kind} receipt embedding_config")

    current = snapshot.db_embedding_config
    if current is not None and any(getattr(current, field) != getattr(identity, field) for field in DRIFT_FIELDS):
        raise RagProjectionError("rag_embedding_changed", "user_embedding_configs changed; rebuild pending")
    return identity
