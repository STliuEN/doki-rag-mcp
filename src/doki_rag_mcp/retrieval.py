from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Sequence
from typing import Any

from rank_bm25 import BM25Okapi

from doki_rag_mcp.chroma_reader import ChromaReadOnlyReader
from doki_rag_mcp.clients import EmbeddingClient, build_chat_client, build_embedding_client
from doki_rag_mcp.config import RagMcpConfig, is_loopback_url, redact_url
from doki_rag_mcp.embedding_identity import resolve_embedding_identity
from doki_rag_mcp.errors import VALID_ERROR_CODES, RagProjectionError
from doki_rag_mcp.models import (
    EmbeddingIdentity,
    RagGetSourceChunksResponse,
    RagListSourcesResponse,
    RagSearchAndSummarizeResponse,
    RagSearchResponse,
    RagStatusResponse,
    SearchHit,
    UserRagSnapshot,
)
from doki_rag_mcp.reranker import LocalCrossEncoderReranker
from doki_rag_mcp.sql_snapshot import SqlSnapshotReader


def _tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for part in re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE):
        if re.search(r"[\u3400-\u9fff\uf900-\ufaff]", part):
            chars = list(part)
            tokens.extend(chars)
            tokens.extend(part[index : index + 2] for index in range(max(0, len(part) - 1)))
        else:
            tokens.append(part)
    return tokens


class HybridRagService:
    def __init__(
        self,
        config: RagMcpConfig,
        *,
        sql_reader: Any | None = None,
        chroma_reader: Any | None = None,
        embedding_client_factory: Callable[[EmbeddingIdentity], EmbeddingClient] | None = None,
        chat_client: Any | None = None,
        reranker: Any | None = None,
    ) -> None:
        self.config = config
        self.sql_reader = sql_reader or SqlSnapshotReader(config)
        if chroma_reader is None:
            directory = config.require_chroma_path()
            # PersistentClient would initialize an empty store on a mistyped path.
            if not (directory / "chroma.sqlite3").is_file():
                raise RagProjectionError("chroma_path_required", "Expected an existing Chroma projection")
            chroma_reader = ChromaReadOnlyReader(directory)
        self.chroma_reader = chroma_reader
        self.embedding_client_factory = embedding_client_factory or (
            lambda identity: build_embedding_client(identity, timeout_seconds=config.embed_timeout_seconds)
        )
        self._embedding_clients: dict[EmbeddingIdentity, EmbeddingClient] = {}
        self.chat_client = chat_client or build_chat_client(config)
        self.reranker = reranker or LocalCrossEncoderReranker(config.reranker_model_path)

    def _embedding_client(self, identity: EmbeddingIdentity) -> EmbeddingClient:
        client = self._embedding_clients.get(identity)
        if client is None:
            client = self.embedding_client_factory(identity)
            self._embedding_clients[identity] = client
        return client

    def _embed_query(self, identity: EmbeddingIdentity, text: str) -> list[float]:
        client = self._embedding_client(identity)
        # The tag may be replaced by a same-width model while Ollama embeds the query.
        client.verify_model_digest(identity.model_digest)
        vector = client.embed_query(text)
        if len(vector) != identity.dimension:
            raise RagProjectionError("rag_embedding_dimension_mismatch", "Query vector length differs from dimension")
        client.verify_model_digest(identity.model_digest)
        return vector

    @staticmethod
    def _reason(error: Exception) -> str:
        return error.code if isinstance(error, RagProjectionError) else "rag_sql_unavailable"

    @staticmethod
    def _valid_timing(values: dict[str, float]) -> dict[str, float]:
        return {key: float(value) if math.isfinite(value) and value >= 0 else 0.0 for key, value in values.items()}

    @staticmethod
    def _candidates(snapshot: UserRagSnapshot, include_notes: bool) -> list[tuple[str, Any]]:
        return [
            (kind, artifact)
            for kind, artifact in snapshot.artifacts.items()
            if (kind == "knowledge" or include_notes and kind == "notes") and artifact.chunk_count > 0
        ]

    def search(
        self,
        query: str,
        *,
        top_k: int = 6,
        include_notes: bool = True,
        use_bm25: bool = True,
        use_hyde: bool = False,
        use_rerank: bool = False,
        vector_weight: float = 0.7,
        source_ids: Sequence[str] | None = None,
    ) -> RagSearchResponse:
        started = time.perf_counter()
        timings = dict.fromkeys(("snapshot", "hyde", "embed", "vector", "bm25", "rerank", "total"), 0.0)
        retrieval_query = query.strip() if isinstance(query, str) else ""
        try:
            if not retrieval_query or len(retrieval_query) > 4000:
                raise RagProjectionError("rag_config_invalid", "query must contain 1 to 4000 characters")
            if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 50:
                raise RagProjectionError("rag_config_invalid", "top_k must be between 1 and 50")
            if (
                isinstance(vector_weight, bool)
                or not isinstance(vector_weight, (int, float))
                or not math.isfinite(vector_weight)
                or not 0 <= vector_weight <= 1
            ):
                raise RagProjectionError("rag_config_invalid", "vector_weight must be finite and between 0 and 1")
            owner = self.config.require_owner_id()
            phase = time.perf_counter()
            snapshot = self.sql_reader.read_snapshot(owner)
            timings["snapshot"] = (time.perf_counter() - phase) * 1000
            identity = resolve_embedding_identity(snapshot)
            targets = self._candidates(snapshot, include_notes)
            if use_hyde:
                phase = time.perf_counter()
                retrieval_query = self.chat_client.complete(
                    "Write a concise hypothetical document answering the query. Return only the document.",
                    retrieval_query,
                    temperature=0.2,
                    max_tokens=512,
                ).strip()
                if not retrieval_query:
                    raise RagProjectionError("rag_llm_unavailable", "HyDE returned empty text")
                timings["hyde"] = (time.perf_counter() - phase) * 1000
            if not targets:
                self.sql_reader.assert_snapshot_current(owner, snapshot)
                timings["total"] = (time.perf_counter() - started) * 1000
                return RagSearchResponse(
                    status="ready", query=query, retrieval_query=retrieval_query,
                    generation=snapshot.generation_map(), hits=[], timing_ms=self._valid_timing(timings)
                )
            phase = time.perf_counter()
            embedding = self._embed_query(identity, retrieval_query)
            timings["embed"] = (time.perf_counter() - phase) * 1000
            phase = time.perf_counter()
            hits: list[SearchHit] = []
            for _, artifact in targets:
                hits.extend(self.chroma_reader.query_vector(owner, artifact, embedding, top_k * 3))
            if source_ids is not None:
                allowed = set(source_ids)
                hits = [hit for hit in hits if hit.source_id in allowed]
            timings["vector"] = (time.perf_counter() - phase) * 1000
            if use_bm25 and hits:
                phase = time.perf_counter()
                all_chunks = []
                for _, artifact in targets:
                    all_chunks.extend(
                        chunk
                        for chunk in self.chroma_reader.read_all_chunks(owner, artifact)
                        if source_ids is None or chunk.source_id in set(source_ids)
                    )
                corpus = [_tokens(chunk.text) for chunk in all_chunks]
                if corpus:
                    scores = BM25Okapi(corpus).get_scores(_tokens(query))
                    max_score = max(scores, default=0.0)
                    chunk_scores = {
                        (chunk.index_kind, chunk.chunk_id): max(0.0, float(score / max_score))
                        if max_score > 0 else 0.0
                        for chunk, score in zip(all_chunks, scores, strict=True)
                    }
                    hits = [
                        hit.model_copy(
                            update={
                                "score": float(vector_weight) * hit.score
                                + (1.0 - float(vector_weight))
                                * chunk_scores.get((hit.index_kind, hit.chunk_id), 0.0)
                            }
                        )
                        for hit in hits
                    ]
                timings["bm25"] = (time.perf_counter() - phase) * 1000
            unique: dict[tuple[str, str], SearchHit] = {}
            for hit in hits:
                key = (hit.index_kind, hit.chunk_id)
                if key not in unique or hit.score > unique[key].score:
                    unique[key] = hit
            hits = list(unique.values())
            hits.sort(key=lambda hit: (-hit.score, hit.index_kind, hit.source_id, hit.position, hit.chunk_id))
            if use_rerank:
                phase = time.perf_counter()
                hits = self.reranker.rerank(query, hits[: top_k * 3])
                timings["rerank"] = (time.perf_counter() - phase) * 1000
            hits.sort(key=lambda hit: (-hit.score, hit.index_kind, hit.source_id, hit.position, hit.chunk_id))
            phase = time.perf_counter()
            self.sql_reader.assert_snapshot_current(owner, snapshot)
            timings["snapshot"] += (time.perf_counter() - phase) * 1000
            timings["total"] = (time.perf_counter() - started) * 1000
            return RagSearchResponse(
                status="ready", query=query, retrieval_query=retrieval_query,
                generation=snapshot.generation_map(), hits=hits[:top_k], timing_ms=self._valid_timing(timings)
            )
        except Exception as exc:
            timings["total"] = (time.perf_counter() - started) * 1000
            return RagSearchResponse.degraded(
                query=query if isinstance(query, str) else "",
                reason=self._reason(exc),
                timing_ms=self._valid_timing(timings),
            )

    def list_sources(
        self, *, kind: str = "all", keyword: str | None = None, limit: int = 50
    ) -> RagListSourcesResponse:
        try:
            owner = self.config.require_owner_id()
            snapshot = self.sql_reader.read_snapshot(owner)
            total, sources = self.chroma_reader.list_sources(
                owner, snapshot.artifacts, kind=kind, keyword=keyword, limit=limit
            )
            self.sql_reader.assert_snapshot_current(owner, snapshot)
            return RagListSourcesResponse(
                status="ready", total=total, sources=sources, generation=snapshot.generation_map()
            )
        except Exception as exc:
            return RagListSourcesResponse.degraded(reason=self._reason(exc))

    def get_source_chunks(
        self, source_id: str, *, index_kind: str | None = None, start_position: int = 0, limit: int = 10
    ) -> RagGetSourceChunksResponse:
        try:
            owner = self.config.require_owner_id()
            snapshot = self.sql_reader.read_snapshot(owner)
            title, resolved_kind, total, chunks = self.chroma_reader.get_source_chunks(
                owner, snapshot.artifacts, source_id=source_id, index_kind=index_kind,
                start_position=start_position, limit=limit,
            )
            self.sql_reader.assert_snapshot_current(owner, snapshot)
            return RagGetSourceChunksResponse(
                status="ready", source_id=source_id, title=title, index_kind=resolved_kind,
                total_chunks=total, chunks=chunks,
            )
        except Exception as exc:
            return RagGetSourceChunksResponse.degraded(
                source_id=source_id, reason=self._reason(exc)
            )

    def search_and_summarize(
        self, query: str, *, top_k: int = 6, include_notes: bool = True,
        use_bm25: bool = True, source_ids: Sequence[str] | None = None,
    ) -> RagSearchAndSummarizeResponse:
        result = self.search(
            query, top_k=top_k, include_notes=include_notes, use_bm25=use_bm25, source_ids=source_ids
        )
        if result.status == "degraded":
            return RagSearchAndSummarizeResponse.degraded(
                query=query, reason=result.degraded_reason or "rag_sql_unavailable"
            )
        if not result.hits:
            return RagSearchAndSummarizeResponse(
                status="ready", query=query, summary="", hits=[], generation=result.generation
            )
        citations = "\n\n".join(
            f"[{hit.source_id} / {hit.title} / chunk {hit.chunk_id}]\n{hit.text}" for hit in result.hits
        )
        try:
            summary = self.chat_client.complete(
                "Summarize the evidence in response to the query. Cite using supplied source and chunk references.",
                f"Query: {query}\n\nEvidence:\n{citations}", temperature=0.2, max_tokens=1200,
            )
            return RagSearchAndSummarizeResponse(
                status="ready", query=query, summary=summary, hits=result.hits, generation=result.generation
            )
        except Exception as exc:
            return RagSearchAndSummarizeResponse.degraded(query=query, reason=self._reason(exc))

    def status(self) -> RagStatusResponse:
        configured = bool(self.config.owner_id)
        mysql: dict[str, Any] = {"ok": False}
        chroma: dict[str, Any] = {"ok": False}
        generations: dict[str, Any] = {}
        embedding: dict[str, Any] = {}
        reason = None
        try:
            owner = self.config.require_owner_id()
            mysql = self.sql_reader.ping()
            if mysql.get("ok"):
                snapshot = self.sql_reader.read_snapshot(owner)
                mysql["snapshot"] = {
                    "status": snapshot.status,
                    "revision": snapshot.revision,
                    "source_digest": snapshot.source_digest,
                }
                generations = {
                    kind: {
                        "generation_id": item.generation_id,
                        "generation_seq": item.generation_seq,
                        "chunk_count": item.chunk_count,
                    }
                    for kind, item in snapshot.artifacts.items()
                }
                chroma = self.chroma_reader.inspect_collections(owner, snapshot.artifacts)
                chroma_ok = all(bool(item.get("available")) for item in chroma.values())
                chroma["ok"] = chroma_ok
                if not chroma_ok:
                    reason = next(
                        (
                            str(item.get("error"))
                            for item in chroma.values()
                            if isinstance(item, dict)
                            and not item.get("available")
                            and item.get("error") in VALID_ERROR_CODES
                        ),
                        "rag_artifact_missing",
                    )
                embedding, embedding_reason = self._embedding_status(snapshot)
                reason = reason or embedding_reason
            else:
                reason = "rag_sql_unavailable"
        except Exception as exc:
            reason = self._reason(exc)
        return RagStatusResponse(
            status="ready" if reason is None else "degraded", degraded_reason=reason,
            owner_configured=configured, mysql=mysql, chroma=chroma,
            embedding=embedding, generations=generations,
        )

    def _embedding_status(self, snapshot: UserRagSnapshot) -> tuple[dict[str, Any], str | None]:
        try:
            identity = resolve_embedding_identity(snapshot)
        except RagProjectionError as exc:
            return {"identity_check": exc.code}, exc.code
        summary: dict[str, Any] = {
            "provider": identity.provider,
            "model_type": identity.model_type,
            "model_name": identity.model_name,
            "base_url": redact_url(identity.base_url),
            "loopback": is_loopback_url(identity.base_url),
            "model_digest": identity.model_digest,
            "dimension": identity.dimension,
        }
        if not any(artifact.chunk_count > 0 for artifact in snapshot.artifacts.values()):
            return {**summary, "identity_check": "skipped_empty_index"}, None
        try:
            self._embedding_client(identity).verify_model_digest(identity.model_digest)
        except RagProjectionError as exc:
            return {**summary, "identity_check": exc.code}, exc.code
        return {**summary, "identity_check": "passed"}, None
