from __future__ import annotations

import ast
import re
from pathlib import Path
from uuid import uuid4

import chromadb
import pytest
from chromadb.config import Settings
from factories import embedding_config

from doki_rag_mcp.chroma_reader import ChromaReadOnlyReader
from doki_rag_mcp.embedding_identity import embedding_fingerprint
from doki_rag_mcp.errors import RagProjectionError
from doki_rag_mcp.models import ArtifactSnapshot

OWNER = str(uuid4())
GENERATION = str(uuid4())


def make_artifact(kind: str = "knowledge", generation: str = GENERATION, chunk_count: int = 0) -> ArtifactSnapshot:
    return ArtifactSnapshot(
        index_kind=kind,
        generation_id=generation,
        generation_seq=1,
        head_revision=1,
        collection_name=ChromaReadOnlyReader.expected_collection_name(kind, generation),
        manifest_digest="digest",
        embedding_fingerprint=embedding_fingerprint(embedding_config()),
        embedding_config=embedding_config(),
        receipt={"dimension": 3},
        chunk_count=chunk_count,
    )


def make_reader(tmp_path: Path) -> ChromaReadOnlyReader:
    return ChromaReadOnlyReader(tmp_path)


def create_collection(
    reader: ChromaReadOnlyReader,
    artifact: ArtifactSnapshot,
    metadata: dict[str, object] | None = None,
):
    client = chromadb.PersistentClient(
        path=str(reader.persist_directory),
        settings=Settings(anonymized_telemetry=False),
    )
    collection_metadata = metadata or {
        "e5_owner": OWNER,
        "e5_generation": artifact.generation_id,
        "e5_kind": artifact.index_kind,
        "e5_format": 1,
    }
    return client.create_collection(name=artifact.collection_name, metadata=collection_metadata)


def add_chunks(collection, artifact: ArtifactSnapshot, source_id: str, title: str, count: int = 1) -> None:
    collection.add(
        ids=[f"{source_id}-{position}" for position in range(count)],
        documents=[f"text {position}" for position in range(count)],
        embeddings=[[1.0, 0.0, 0.0] for _ in range(count)],
        metadatas=[
            {
                "user_id": OWNER,
                "generation": artifact.generation_id,
                "chunk_id": f"{source_id}-{position}",
                "index_kind": artifact.index_kind,
                "source_id": source_id,
                "source_digest": "source-digest",
                "position": position,
                "title": title,
                "page": position + 1,
            }
            for position in range(count)
        ],
    )


def test_real_persistent_client_and_query(tmp_path: Path) -> None:
    artifact = make_artifact(chunk_count=1)
    reader = make_reader(tmp_path)
    collection = create_collection(reader, artifact)
    add_chunks(collection, artifact, "doc-a", "Alpha", count=1)

    hits = reader.query_vector(OWNER, artifact, [1.0, 0.0, 0.0], 5)

    assert len(hits) == 1
    assert hits[0].chunk_id == "doc-a-0"
    assert hits[0].score == pytest.approx(1.0)


@pytest.mark.parametrize("legacy", [False, True])
def test_accepts_exact_collection_metadata(tmp_path: Path, legacy: bool) -> None:
    artifact = make_artifact()
    reader = make_reader(tmp_path)
    metadata = {"e5_owner": OWNER, "e5_generation": GENERATION, "e5_kind": "knowledge"}
    if not legacy:
        metadata["e5_format"] = 1
    create_collection(reader, artifact, metadata)

    assert reader._open_collection(OWNER, artifact).count() == 0


@pytest.mark.parametrize(
    "metadata",
    [
        {"e5_owner": OWNER, "e5_generation": GENERATION, "e5_kind": "knowledge", "e5_format": 1, "extra": True},
        {"e5_owner": OWNER, "e5_generation": GENERATION, "e5_kind": "knowledge", "e5_format": True},
    ],
)
def test_rejects_non_exact_collection_metadata(tmp_path: Path, metadata: dict[str, object]) -> None:
    artifact = make_artifact()
    reader = make_reader(tmp_path)
    create_collection(reader, artifact, metadata)

    with pytest.raises(RagProjectionError, match="chroma_scope_mismatch"):
        reader._open_collection(OWNER, artifact)


def test_rejects_wrong_owner_and_generation_locators(tmp_path: Path) -> None:
    reader = make_reader(tmp_path)
    artifact = make_artifact()
    collection = create_collection(reader, artifact)
    add_chunks(collection, artifact, "doc-a", "Alpha")

    with pytest.raises(RagProjectionError, match="chroma_scope_mismatch"):
        reader._open_collection(str(uuid4()), artifact)
    wrong_generation = make_artifact(generation=str(uuid4()))
    with pytest.raises(RagProjectionError, match="chroma_locator_invalid"):
        reader._open_collection(
            OWNER, wrong_generation.model_copy(update={"collection_name": artifact.collection_name})
        )
    with pytest.raises(RagProjectionError, match="chroma_hit_scope_mismatch"):
        reader._validate_chunk(
            "doc-a-0",
            "text",
            {
                "user_id": OWNER,
                "generation": str(uuid4()),
                "chunk_id": "doc-a-0",
                "index_kind": "knowledge",
            },
            OWNER,
            artifact,
        )


def test_empty_collection_returns_no_hits(tmp_path: Path) -> None:
    artifact = make_artifact()
    reader = make_reader(tmp_path)
    create_collection(reader, artifact)

    assert reader.query_vector(OWNER, artifact, [1.0, 0.0, 0.0], 5) == []


def test_list_sources_filters_and_sorts(tmp_path: Path) -> None:
    reader = make_reader(tmp_path)
    knowledge = make_artifact("knowledge", str(uuid4()), 2)
    notes = make_artifact("notes", str(uuid4()), 1)
    knowledge_collection = create_collection(reader, knowledge)
    add_chunks(knowledge_collection, knowledge, "z-source", "Zulu", count=1)
    add_chunks(knowledge_collection, knowledge, "a-source", "Alpha", count=1)
    notes_collection = create_collection(reader, notes)
    add_chunks(notes_collection, notes, "note-id", "Alpha note", count=1)

    total, sources = reader.list_sources(OWNER, {"knowledge": knowledge, "notes": notes}, keyword="ALPHA")

    assert total == 2
    assert [(source.index_kind, source.title) for source in sources] == [
        ("knowledge", "Alpha"),
        ("notes", "Alpha note"),
    ]
    assert reader.list_sources(OWNER, {"knowledge": knowledge, "notes": notes}, kind="knowledge", limit=1)[0] == 2


def test_get_source_chunks_paginates_and_reports_missing(tmp_path: Path) -> None:
    reader = make_reader(tmp_path)
    artifact = make_artifact(chunk_count=3)
    collection = create_collection(reader, artifact)
    add_chunks(collection, artifact, "doc", "Document", count=3)

    title, kind, total, items = reader.get_source_chunks(
        OWNER, {"knowledge": artifact}, source_id="doc", start_position=1, limit=1
    )

    assert (title, kind, total) == ("Document", "knowledge", 3)
    assert [(item.chunk_id, item.position) for item in items] == [("doc-1", 1)]
    with pytest.raises(RagProjectionError, match="rag_source_not_found"):
        reader.get_source_chunks(OWNER, {"knowledge": artifact}, source_id="absent")


def test_source_collection_metadata_is_checked_before_rows(tmp_path: Path) -> None:
    artifact = make_artifact()
    row_metadata = {
        "user_id": OWNER,
        "generation": str(uuid4()),
        "chunk_id": "chunk",
        "index_kind": "knowledge",
        "source_id": "doc",
        "source_digest": "digest",
        "position": 0,
        "title": "Doc",
        "page": 1,
    }

    class CollectionStub:
        metadata = {
            "e5_owner": OWNER,
            "e5_generation": artifact.generation_id,
            "e5_kind": "knowledge",
            "e5_format": 1,
        }

        def count(self) -> int:
            return 1

        def get(self, **kwargs: object) -> dict[str, object]:
            return {"ids": ["chunk"], "documents": ["text"], "metadatas": [row_metadata]}

    class ClientStub:
        def get_collection(self, **kwargs: object) -> CollectionStub:
            return CollectionStub()

    reader = ChromaReadOnlyReader(tmp_path, client_factory=lambda path: ClientStub())

    with pytest.raises(RagProjectionError, match="chroma_hit_scope_mismatch"):
        reader.read_all_chunks(OWNER, artifact)


def test_reader_has_no_mutating_chroma_calls() -> None:
    source = Path(__file__).parents[1] / "src" / "doki_rag_mcp" / "chroma_reader.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    forbidden = {
        "create_collection",
        "get_or_create_collection",
        "add",
        "upsert",
        "update",
        "delete",
        "delete_collection",
    }
    invoked = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }

    assert not (forbidden & invoked)
    assert re.search(r"\.get_collection\(", source.read_text(encoding="utf-8"))
