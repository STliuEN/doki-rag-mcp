from __future__ import annotations

from uuid import uuid4

import chromadb
import pytest
from chromadb.config import Settings
from factories import DIMENSION, MODEL_DIGEST, MODEL_NAME, embedding_config, make_artifact
from factories import make_snapshot as build_snapshot

from doki_rag_mcp.config import RagMcpConfig
from doki_rag_mcp.errors import RagProjectionError
from doki_rag_mcp.models import Chunk, SearchHit, UserRagSnapshot
from doki_rag_mcp.retrieval import HybridRagService

OWNER = str(uuid4())


def make_snapshot(count: int = 2) -> UserRagSnapshot:
    return build_snapshot(OWNER, chunk_count=count)


def make_hit(text: str, source_id: str = "doc", score: float = 0.5, position: int = 0) -> SearchHit:
    return SearchHit(
        chunk_id=f"{source_id}-{position}", source_id=source_id, title=source_id.title(),
        index_kind="knowledge", position=position, page=position + 1, score=score,
        text=text, source_digest="source-digest",
    )


class Sql:
    def __init__(self, snapshot: UserRagSnapshot | None = None, drift: bool = False) -> None:
        self.snapshot = snapshot or make_snapshot()
        self.drift = drift

    def read_snapshot(self, owner: str) -> UserRagSnapshot:
        assert owner == OWNER
        return self.snapshot

    def assert_snapshot_current(self, owner: str, snapshot: UserRagSnapshot) -> None:
        if self.drift:
            raise RagProjectionError("rag_snapshot_changed")

    def ping(self) -> dict[str, object]:
        return {"ok": True}


class Chroma:
    def __init__(self, hits: list[SearchHit] | None = None, chunks: list[Chunk] | None = None) -> None:
        self.hits = hits or [make_hit("中文检索文档", "doc-a"), make_hit("other text", "doc-b", 0.4, 1)]
        self.chunks = chunks or [
            Chunk(
                chunk_id="doc-a-0", source_id="doc-a", source_digest="d", index_kind="knowledge",
                position=0, title="Doc A", page=1, text="中文检索文档",
            ),
            Chunk(
                chunk_id="doc-b-1", source_id="doc-b", source_digest="d", index_kind="knowledge",
                position=1, title="Doc B", page=2, text="other text",
            ),
            Chunk(
                chunk_id="doc-c-2", source_id="doc-c", source_digest="d", index_kind="knowledge",
                position=2, title="Doc C", page=3, text="irrelevant phrase",
            ),
        ]
        self.queries = 0

    def query_vector(self, owner, artifact, embedding, top_k):
        self.queries += 1
        return self.hits if artifact.index_kind == "knowledge" else []

    def read_all_chunks(self, owner, artifact):
        return self.chunks if artifact.index_kind == "knowledge" else []

    def list_sources(self, owner, artifacts, **kwargs):
        return 0, []

    def get_source_chunks(self, owner, artifacts, **kwargs):
        raise RagProjectionError("rag_source_not_found")

    def inspect_collections(self, owner, artifacts):
        return {kind: {"available": True, "count": artifact.chunk_count} for kind, artifact in artifacts.items()}


class Embed:
    def __init__(self, vector: list[float] | None = None, verify_error: Exception | None = None) -> None:
        self.vector = [1.0] * DIMENSION if vector is None else vector
        self.verify_error = verify_error
        self.queries: list[str] = []
        self.verified: list[str] = []
        self.identities: list = []

    def verify_model_digest(self, expected_digest: str) -> None:
        self.verified.append(expected_digest)
        if self.verify_error:
            raise self.verify_error

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return self.vector

    def factory(self, identity):
        self.identities.append(identity)
        return self


class Chat:
    def __init__(self, result: str = "假设文档", error: Exception | None = None) -> None:
        self.result, self.error, self.prompts = result, error, []

    def complete(self, system_prompt, user_prompt, **kwargs):
        self.prompts.append(user_prompt)
        if self.error:
            raise self.error
        return self.result


@pytest.fixture
def config() -> RagMcpConfig:
    return RagMcpConfig(owner_id=OWNER)


def test_default_service_opens_configured_chroma_store(tmp_path):
    chromadb.PersistentClient(path=str(tmp_path), settings=Settings(anonymized_telemetry=False))
    service = HybridRagService(RagMcpConfig(owner_id=OWNER, chroma_persist_directory=str(tmp_path)))
    assert service.chroma_reader.persist_directory == tmp_path.resolve()


def test_default_service_does_not_initialize_missing_store(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(RagProjectionError) as failure:
        HybridRagService(RagMcpConfig(owner_id=OWNER, chroma_persist_directory=str(missing)))
    assert failure.value.code == "chroma_path_required"
    assert not missing.exists()


def test_hybrid_fusion_and_deterministic_tie_order(config):
    chroma = Chroma([
        make_hit("中文检索文档", "doc-b", 0.5),
        make_hit("中文检索文档", "doc-a", 0.5),
    ], chunks=[
        Chunk(
            chunk_id="doc-a-0", source_id="doc-a", source_digest="d", index_kind="knowledge",
            position=0, title="Doc A", page=1, text="中文检索文档",
        ),
        Chunk(
            chunk_id="doc-b-0", source_id="doc-b", source_digest="d", index_kind="knowledge",
            position=0, title="Doc B", page=1, text="different content",
        ),
        Chunk(
            chunk_id="doc-c-0", source_id="doc-c", source_digest="d", index_kind="knowledge",
            position=0, title="Doc C", page=1, text="完全无关",
        ),
        Chunk(
            chunk_id="doc-d-0", source_id="doc-d", source_digest="d", index_kind="knowledge",
            position=0, title="Doc D", page=1, text="another unrelated phrase",
        ),
    ])
    service = HybridRagService(config, sql_reader=Sql(), chroma_reader=chroma, embedding_client_factory=Embed().factory)
    response = service.search("中文检索", top_k=2, vector_weight=0.0)
    assert response.status == "ready"
    assert response.hits[0].score > 0
    assert response.hits[0].source_id == "doc-a"
    tied = service.search("中文检索", top_k=2, use_bm25=False)
    assert [hit.source_id for hit in tied.hits] == ["doc-a", "doc-b"]
    assert all(value >= 0 for value in response.timing_ms.values())


def test_empty_index_skips_embedding(config):
    snapshot = make_snapshot(count=0)
    embed = Embed()
    response = HybridRagService(
        config, sql_reader=Sql(snapshot), chroma_reader=Chroma(), embedding_client_factory=embed.factory
    ).search("hello")
    assert response.status == "ready" and response.hits == []
    assert embed.queries == [] and embed.verified == []


def test_hyde_rerank_and_reranker_degradation(config):
    chat = Chat("hypothetical text")
    embed = Embed()
    reranker = type("Reranker", (), {"rerank": lambda self, query, hits: list(reversed(hits))})()
    response = HybridRagService(
        config, sql_reader=Sql(), chroma_reader=Chroma(), embedding_client_factory=embed.factory,
        chat_client=chat, reranker=reranker,
    ).search("query", use_hyde=True, use_rerank=True, use_bm25=False)
    assert response.status == "ready" and embed.queries == ["hypothetical text"]
    def raise_reranker_error(self, query, hits):
        raise RagProjectionError("rag_reranker_unavailable")

    broken = type("Reranker", (), {"rerank": raise_reranker_error})()
    degraded = HybridRagService(
        config, sql_reader=Sql(), chroma_reader=Chroma(), embedding_client_factory=Embed().factory, reranker=broken
    ).search("query", use_rerank=True)
    assert degraded.status == "degraded" and degraded.degraded_reason == "rag_reranker_unavailable"


def test_snapshot_drift_fails_closed(config):
    response = HybridRagService(
        config, sql_reader=Sql(drift=True), chroma_reader=Chroma(), embedding_client_factory=Embed().factory
    ).search("query", use_bm25=False)
    assert response.status == "degraded" and response.degraded_reason == "rag_snapshot_changed"
    assert response.hits == []


def test_search_and_summarize_ready_and_llm_failure(config):
    service = HybridRagService(
        config, sql_reader=Sql(), chroma_reader=Chroma(),
        embedding_client_factory=Embed().factory, chat_client=Chat("summary"),
    )
    result = service.search_and_summarize("query", use_bm25=False)
    assert result.status == "ready" and result.summary == "summary"
    broken = Chat(error=RagProjectionError("rag_llm_unavailable"))
    failed = HybridRagService(
        config, sql_reader=Sql(), chroma_reader=Chroma(), embedding_client_factory=Embed().factory, chat_client=broken
    ).search_and_summarize("query", use_bm25=False)
    assert failed.status == "degraded" and failed.degraded_reason == "rag_llm_unavailable"


def test_query_embedding_uses_recorded_identity_and_live_digest(config):
    embed = Embed()
    response = HybridRagService(
        config, sql_reader=Sql(), chroma_reader=Chroma(), embedding_client_factory=embed.factory
    ).search("query", use_bm25=False)
    assert response.status == "ready"
    assert [identity.model_name for identity in embed.identities] == [MODEL_NAME]
    assert embed.verified == [MODEL_DIGEST, MODEL_DIGEST]


def test_embedding_client_is_reused_but_digest_checked_every_query(config):
    embed = Embed()
    service = HybridRagService(config, sql_reader=Sql(), chroma_reader=Chroma(), embedding_client_factory=embed.factory)
    service.search("first", use_bm25=False)
    service.search("second", use_bm25=False)
    assert len(embed.identities) == 1
    assert embed.verified == [MODEL_DIGEST] * 4


def test_model_replaced_during_embedding_discards_same_width_vector(config):
    class ReplacedModel(Embed):
        def embed_query(self, text):
            self.verify_error = RagProjectionError("rag_embedding_changed")
            return super().embed_query(text)

    chroma = Chroma()
    embed = ReplacedModel()
    response = HybridRagService(
        config, sql_reader=Sql(), chroma_reader=chroma, embedding_client_factory=embed.factory
    ).search("query")
    assert response.degraded_reason == "rag_embedding_changed"
    assert response.hits == [] and chroma.queries == 0


@pytest.mark.parametrize("code", ["rag_embedding_changed", "rag_embedding_unavailable"])
def test_live_identity_failure_fails_closed_before_vector_query(config, code):
    chroma = Chroma()
    embed = Embed(verify_error=RagProjectionError(code))
    response = HybridRagService(
        config, sql_reader=Sql(), chroma_reader=chroma, embedding_client_factory=embed.factory
    ).search("query")
    assert response.status == "degraded" and response.degraded_reason == code
    assert embed.queries == [] and chroma.queries == 0


def test_query_vector_length_must_match_recorded_dimension(config):
    chroma = Chroma()
    response = HybridRagService(
        config, sql_reader=Sql(), chroma_reader=chroma, embedding_client_factory=Embed(vector=[1.0]).factory
    ).search("query")
    assert response.status == "degraded" and response.degraded_reason == "rag_embedding_dimension_mismatch"
    assert chroma.queries == 0


def test_inconsistent_records_fail_closed_even_for_empty_index(config):
    snapshot = build_snapshot(OWNER, chunk_count=0, knowledge=make_artifact(
        "knowledge", chunk_count=0, config=embedding_config(model_name="other"),
    ))
    embed = Embed()
    response = HybridRagService(
        config, sql_reader=Sql(snapshot), chroma_reader=Chroma(), embedding_client_factory=embed.factory
    ).search("query")
    assert response.status == "degraded" and response.degraded_reason == "rag_embedding_changed"
    assert embed.identities == []


def test_status_reports_recorded_identity_and_live_check(config):
    embed = Embed()
    status = HybridRagService(
        config, sql_reader=Sql(), chroma_reader=Chroma(), embedding_client_factory=embed.factory
    ).status()
    assert status.status == "ready"
    assert status.embedding["model_name"] == MODEL_NAME
    assert status.embedding["model_digest"] == MODEL_DIGEST
    assert status.embedding["dimension"] == DIMENSION
    assert status.embedding["identity_check"] == "passed"
    assert embed.verified == [MODEL_DIGEST]


def test_status_degrades_on_live_identity_failure(config):
    embed = Embed(verify_error=RagProjectionError("rag_embedding_unavailable"))
    status = HybridRagService(
        config, sql_reader=Sql(), chroma_reader=Chroma(), embedding_client_factory=embed.factory
    ).status()
    assert status.status == "degraded" and status.degraded_reason == "rag_embedding_unavailable"
    assert status.embedding["identity_check"] == "rag_embedding_unavailable"


def test_status_skips_live_check_for_empty_index(config):
    embed = Embed()
    status = HybridRagService(
        config, sql_reader=Sql(make_snapshot(count=0)), chroma_reader=Chroma(), embedding_client_factory=embed.factory
    ).status()
    assert status.status == "ready"
    assert status.embedding["identity_check"] == "skipped_empty_index"
    assert embed.identities == []
