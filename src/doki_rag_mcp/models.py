"""Frozen internal domain models and MCP tool response schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

IndexKind = Literal["knowledge", "notes"]
ToolStatus = Literal["ready", "degraded"]


class ArtifactSnapshot(BaseModel):
    """Read-only active projection artifact for a single index_kind."""

    model_config = ConfigDict(frozen=True)

    index_kind: IndexKind
    generation_id: str  # str(rag_generations.id) canonical UUID (used as Chroma e5_generation)
    generation_seq: int  # rag_generations.generation BigInteger sequence number
    head_revision: int
    collection_name: str
    manifest_digest: str
    embedding_fingerprint: str = Field(min_length=1)  # rag_generations.embedding_fingerprint
    embedding_config: dict[str, Any]  # rag_artifacts.embedding_config recorded at build time
    receipt: dict[str, Any] = Field(default_factory=dict)
    chunk_count: int = Field(ge=0)
    cleanup_status: str = "retained"


class EmbeddingIdentity(BaseModel):
    """Query embedding identity recorded by the control plane (contract query_embedding.embedding_config_keys)."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    provider: str = Field(min_length=1)
    model_type: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    model_digest: str = Field(min_length=1)
    dimension: int = Field(gt=0)
    normalization: str = Field(min_length=1)
    preprocessing: str = Field(min_length=1)


class EmbeddingConfigRecord(BaseModel):
    """Optional user_embedding_configs row from MySQL."""

    model_config = ConfigDict(frozen=True)

    provider: str
    model_type: str
    model_name: str
    base_url: str
    is_active: bool = True


class UserRagSnapshot(BaseModel):
    """Consistent read-only SQL snapshot for one owner across knowledge + notes."""

    model_config = ConfigDict(frozen=True)

    owner_id: str
    status: str
    revision: int
    query_revision: int
    source_digest: str
    index_config: dict[str, Any] = Field(default_factory=dict)
    query_config: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[IndexKind, ArtifactSnapshot]
    db_embedding_config: EmbeddingConfigRecord | None = None

    def generation_map(self) -> dict[str, str]:
        return {kind: artifact.generation_id for kind, artifact in self.artifacts.items()}


class Chunk(BaseModel):
    """Validated chunk read from a read-only Chroma projection."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    source_id: str
    source_digest: str
    index_kind: IndexKind
    position: int
    title: str
    page: int
    text: str


class SearchHit(BaseModel):
    """Single scored hit returned by rag_search / rag_search_and_summarize."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    source_id: str
    title: str
    index_kind: IndexKind
    position: int
    page: int
    score: float
    text: str
    source_digest: str


class SourceSummary(BaseModel):
    """Aggregated source entry returned by rag_list_sources."""

    model_config = ConfigDict(frozen=True)

    source_id: str
    index_kind: IndexKind
    title: str
    chunk_count: int = Field(ge=0)
    source_digest: str


class SourceChunkItem(BaseModel):
    """Ordered chunk item returned by rag_get_source_chunks."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    position: int
    page: int
    text: str


class RagSearchResponse(BaseModel):
    status: ToolStatus
    degraded_reason: str | None = None
    query: str
    retrieval_query: str
    generation: dict[str, str] = Field(default_factory=dict)
    hits: list[SearchHit] = Field(default_factory=list)
    timing_ms: dict[str, float] = Field(default_factory=dict)

    @classmethod
    def degraded(cls, *, query: str, reason: str, timing_ms: dict[str, float] | None = None) -> RagSearchResponse:
        return cls(
            status="degraded",
            degraded_reason=reason,
            query=query,
            retrieval_query=query,
            generation={},
            hits=[],
            timing_ms=timing_ms or {"total": 0.0},
        )


class RagListSourcesResponse(BaseModel):
    status: ToolStatus
    degraded_reason: str | None = None
    total: int = 0
    generation: dict[str, str] = Field(default_factory=dict)
    sources: list[SourceSummary] = Field(default_factory=list)

    @classmethod
    def degraded(cls, *, reason: str) -> RagListSourcesResponse:
        return cls(status="degraded", degraded_reason=reason, total=0, generation={}, sources=[])


class RagGetSourceChunksResponse(BaseModel):
    status: ToolStatus
    degraded_reason: str | None = None
    source_id: str
    title: str | None = None
    index_kind: IndexKind | None = None
    total_chunks: int = 0
    chunks: list[SourceChunkItem] = Field(default_factory=list)

    @classmethod
    def degraded(cls, *, source_id: str, reason: str) -> RagGetSourceChunksResponse:
        return cls(
            status="degraded",
            degraded_reason=reason,
            source_id=source_id,
            title=None,
            index_kind=None,
            total_chunks=0,
            chunks=[],
        )


class RagSearchAndSummarizeResponse(BaseModel):
    status: ToolStatus
    degraded_reason: str | None = None
    query: str
    summary: str = ""
    hits: list[SearchHit] = Field(default_factory=list)
    generation: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def degraded(cls, *, query: str, reason: str) -> RagSearchAndSummarizeResponse:
        return cls(status="degraded", degraded_reason=reason, query=query, summary="", hits=[], generation={})


class RagStatusResponse(BaseModel):
    status: ToolStatus
    degraded_reason: str | None = None
    owner_configured: bool
    mysql: dict[str, Any] = Field(default_factory=dict)
    chroma: dict[str, Any] = Field(default_factory=dict)
    embedding: dict[str, Any] = Field(default_factory=dict)
    generations: dict[str, Any] = Field(default_factory=dict)
