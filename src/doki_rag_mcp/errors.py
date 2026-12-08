"""Unified error codes strictly aligned with contracts/rag_projection_storage_v1.json."""

from __future__ import annotations

VALID_ERROR_CODES: frozenset[str] = frozenset(
    {
        "rag_owner_missing",
        "rag_sql_unavailable",
        "rag_rebuild_in_progress",
        "rag_config_invalid",
        "rag_generation_missing",
        "rag_generation_scope_mismatch",
        "rag_artifact_missing",
        "rag_artifact_stale",
        "rag_embedding_unavailable",
        "rag_embedding_dimension_mismatch",
        "rag_embedding_changed",
        "rag_chunk_count_changed",
        "rag_candidate_invalid",
        "rag_llm_unavailable",
        "rag_reranker_unavailable",
        "chroma_path_required",
        "chroma_locator_invalid",
        "chroma_scope_mismatch",
        "chroma_hit_scope_mismatch",
        "rag_snapshot_changed",
        "rag_source_not_found",
    }
)


class RagProjectionError(Exception):
    """Fail-closed domain error for read-only RAG snapshot, Chroma, or provider failures."""

    def __init__(self, code: str, detail: str = "") -> None:
        if code not in VALID_ERROR_CODES:
            raise ValueError(f"Unknown RagProjectionError code: {code!r}")
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)
