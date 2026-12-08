"""Strictly read-only access to Chroma projection collections."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

import chromadb
from chromadb.config import Settings

from doki_rag_mcp.errors import RagProjectionError
from doki_rag_mcp.models import ArtifactSnapshot, Chunk, IndexKind, SearchHit, SourceChunkItem, SourceSummary


class ChromaReadOnlyReader:
    def __init__(
        self,
        persist_directory: str | Path,
        client_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self._client = (
            client_factory(self.persist_directory)
            if client_factory is not None
            else chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=Settings(anonymized_telemetry=False),
            )
        )

    @staticmethod
    def expected_collection_name(kind: IndexKind, generation_id: str) -> str:
        if kind not in {"knowledge", "notes"}:
            raise RagProjectionError("chroma_locator_invalid")
        try:
            generation = UUID(generation_id)
        except (ValueError, TypeError, AttributeError) as exc:
            raise RagProjectionError("chroma_locator_invalid") from exc
        if str(generation) != generation_id:
            raise RagProjectionError("chroma_locator_invalid")
        return f"e5_{kind}_{generation.hex}"

    def _open_collection(self, owner_id: str, artifact: ArtifactSnapshot) -> Any:
        expected_name = self.expected_collection_name(artifact.index_kind, artifact.generation_id)
        if artifact.collection_name != expected_name:
            raise RagProjectionError("chroma_locator_invalid")
        try:
            collection = self._client.get_collection(name=artifact.collection_name, embedding_function=None)
        except Exception as exc:
            if exc.__class__.__name__ in {"NotFoundError", "InvalidCollectionException"}:
                raise RagProjectionError("rag_artifact_missing") from exc
            raise
        metadata = collection.metadata
        expected = {
            "e5_owner": owner_id,
            "e5_generation": artifact.generation_id,
            "e5_kind": artifact.index_kind,
        }
        if not isinstance(metadata, dict):
            raise RagProjectionError("chroma_scope_mismatch")
        if metadata == expected:
            return collection
        formatted = {**expected, "e5_format": 1}
        if metadata == formatted and type(metadata.get("e5_format")) is int:
            return collection
        raise RagProjectionError("chroma_scope_mismatch")

    @staticmethod
    def _validate_chunk(
        chunk_id: str,
        text: str,
        metadata: dict[str, Any],
        owner_id: str,
        artifact: ArtifactSnapshot,
    ) -> Chunk:
        if (
            not isinstance(metadata, dict)
            or metadata.get("user_id") != owner_id
            or metadata.get("generation") != artifact.generation_id
            or metadata.get("chunk_id") != chunk_id
            or metadata.get("index_kind") != artifact.index_kind
        ):
            raise RagProjectionError("chroma_hit_scope_mismatch")
        return Chunk(
            chunk_id=chunk_id,
            source_id=metadata["source_id"],
            source_digest=metadata["source_digest"],
            index_kind=artifact.index_kind,
            position=metadata["position"],
            title=metadata["title"],
            page=metadata["page"],
            text=text,
        )

    @classmethod
    def _chunks_from_result(
        cls, result: dict[str, Any], owner_id: str, artifact: ArtifactSnapshot
    ) -> list[Chunk]:
        ids = result.get("ids", [])
        documents = result.get("documents", [])
        metadatas = result.get("metadatas", [])
        if ids and ids[0] is not None and isinstance(ids[0], list):
            ids = ids[0]
            documents = documents[0] if documents else []
            metadatas = metadatas[0] if metadatas else []
        return [
            cls._validate_chunk(chunk_id, text, metadata, owner_id, artifact)
            for chunk_id, text, metadata in zip(ids, documents, metadatas, strict=True)
        ]

    def query_vector(
        self, owner_id: str, artifact: ArtifactSnapshot, query_embedding: list[float], top_k: int
    ) -> list[SearchHit]:
        collection = self._open_collection(owner_id, artifact)
        count = collection.count()
        if count == 0:
            return []
        dimension = artifact.receipt.get("dimension")
        if isinstance(dimension, int) and not isinstance(dimension, bool) and dimension > 0:
            if len(query_embedding) != dimension:
                raise RagProjectionError("rag_embedding_dimension_mismatch")
        result = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
            where={"$and": [{"user_id": owner_id}, {"generation": artifact.generation_id}]},
            include=["documents", "metadatas", "distances"],
        )
        chunks = self._chunks_from_result(result, owner_id, artifact)
        distances = result.get("distances", [[]])[0]
        hits = []
        for chunk, distance in zip(chunks, distances, strict=True):
            score = 1.0 / (1.0 + max(0.0, float(distance)))
            if not math.isfinite(score):
                raise RagProjectionError("chroma_hit_scope_mismatch")
            hits.append(
                SearchHit(
                    chunk_id=chunk.chunk_id,
                    source_id=chunk.source_id,
                    title=chunk.title,
                    index_kind=chunk.index_kind,
                    position=chunk.position,
                    page=chunk.page,
                    score=score,
                    text=chunk.text,
                    source_digest=chunk.source_digest,
                )
            )
        return hits

    def read_all_chunks(self, owner_id: str, artifact: ArtifactSnapshot) -> list[Chunk]:
        collection = self._open_collection(owner_id, artifact)
        count = collection.count()
        result = collection.get(
            where={"$and": [{"user_id": owner_id}, {"generation": artifact.generation_id}]},
            limit=count,
            include=["documents", "metadatas"],
        )
        chunks = self._chunks_from_result(result, owner_id, artifact)
        if len(chunks) != artifact.chunk_count:
            raise RagProjectionError("rag_chunk_count_changed")
        return chunks

    def list_sources(
        self,
        owner_id: str,
        artifacts: dict[IndexKind, ArtifactSnapshot],
        *,
        kind: Literal["all", "knowledge", "notes"] = "all",
        keyword: str | None = None,
        limit: int = 50,
    ) -> tuple[int, list[SourceSummary]]:
        grouped: dict[tuple[IndexKind, str], list[Chunk]] = defaultdict(list)
        for artifact_kind, artifact in artifacts.items():
            if kind != "all" and artifact_kind != kind:
                continue
            for chunk in self.read_all_chunks(owner_id, artifact):
                grouped[(artifact_kind, chunk.source_id)].append(chunk)
        summaries = []
        needle = keyword.casefold() if keyword is not None else None
        for (artifact_kind, source_id), chunks in grouped.items():
            title = chunks[0].title
            if needle is not None and needle not in title.casefold() and needle not in source_id.casefold():
                continue
            summaries.append(
                SourceSummary(
                    source_id=source_id,
                    index_kind=artifact_kind,
                    title=title,
                    chunk_count=len(chunks),
                    source_digest=chunks[0].source_digest,
                )
            )
        summaries.sort(key=lambda source: (source.index_kind, source.title, source.source_id))
        return len(summaries), summaries[:limit]

    def get_source_chunks(
        self,
        owner_id: str,
        artifacts: dict[IndexKind, ArtifactSnapshot],
        *,
        source_id: str,
        index_kind: IndexKind | None = None,
        start_position: int = 0,
        limit: int = 10,
    ) -> tuple[str, IndexKind, int, list[SourceChunkItem]]:
        matching: list[Chunk] = []
        for artifact_kind, artifact in artifacts.items():
            if index_kind is not None and artifact_kind != index_kind:
                continue
            matching.extend(chunk for chunk in self.read_all_chunks(owner_id, artifact) if chunk.source_id == source_id)
        if not matching:
            raise RagProjectionError("rag_source_not_found")
        matching.sort(key=lambda chunk: (chunk.position, chunk.chunk_id))
        resolved_kind = matching[0].index_kind
        if any(chunk.index_kind != resolved_kind for chunk in matching):
            raise RagProjectionError("rag_source_not_found")
        window = [chunk for chunk in matching if chunk.position >= start_position][:limit]
        return (
            matching[0].title,
            resolved_kind,
            len(matching),
            [
                SourceChunkItem(chunk_id=chunk.chunk_id, position=chunk.position, page=chunk.page, text=chunk.text)
                for chunk in window
            ],
        )

    def inspect_collections(self, owner_id: str, artifacts: dict[IndexKind, ArtifactSnapshot]) -> dict[str, object]:
        status: dict[str, object] = {}
        for kind, artifact in artifacts.items():
            try:
                collection = self._open_collection(owner_id, artifact)
                count = collection.count()
                status[kind] = {"available": True, "count": count, "expected_count": artifact.chunk_count}
            except RagProjectionError as exc:
                status[kind] = {"available": False, "error": exc.code}
        return status
