import json
import re
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import pytest
from factories import embedding_config, user_embedding_row

from doki_rag_mcp.config import RagMcpConfig
from doki_rag_mcp.embedding_identity import embedding_fingerprint
from doki_rag_mcp.errors import RagProjectionError
from doki_rag_mcp.sql_snapshot import SqlSnapshotReader

OWNER = str(uuid4())
DIGEST = "a" * 64


def database():
    states = {
        "user_id": OWNER,
        "status": "ready",
        "revision": 4,
        "query_revision": 2,
        "source_digest": DIGEST,
        "index_config": '{"chunk_size": 500}',
        "query_config": '{"top_k": 8}',
    }
    heads = {}
    generations = {}
    artifacts = {}
    for kind in ("knowledge", "notes"):
        generation_id = str(uuid4())
        heads[kind] = {"active_generation_id": generation_id, "staging_generation_id": None, "revision": 11}
        generations[generation_id] = {
            "id": generation_id,
            "generation": 1234567890123,
            "status": "ready",
            "owner_scope_type": "user",
            "owner_scope_id": OWNER,
            "index_kind": kind,
            "embedding_fingerprint": embedding_fingerprint(embedding_config()),
        }
        artifacts[generation_id] = {
            "cleanup_status": "retained",
            "manifest_digest": DIGEST,
            "receipt": '{"chunk_count": 0}',
            "collection_name": f"e5_{kind}_{uuid4().hex}",
            "embedding_config": json.dumps(embedding_config()),
            "chunk_count": 0,
        }
    return {
        "state": states, "heads": heads, "generations": generations, "artifacts": artifacts, "embedding_row": None,
    }


class FakeCursor:
    def __init__(self, db):
        self.db = db
        self.result = None

    def execute(self, query, params=()):
        query = " ".join(query.split())
        if query.startswith("START TRANSACTION") or query == "SELECT 1":
            self.result = {"1": 1} if query == "SELECT 1" else None
        elif "FROM rag_user_states" in query:
            self.result = deepcopy(self.db["state"])
        elif "FROM user_embedding_configs" in query:
            self.result = deepcopy(self.db["embedding_row"])
        elif "FROM rag_generation_heads" in query:
            self.result = deepcopy(self.db["heads"].get(params[-1]))
        elif "FROM rag_generations" in query:
            self.result = deepcopy(self.db["generations"].get(str(params[0])))
        elif "FROM rag_artifacts" in query:
            self.result = deepcopy(self.db["artifacts"].get(str(params[0])))
        else:
            raise AssertionError(f"Unexpected query: {query}")

    def fetchone(self):
        return self.result


class FakeConnection:
    def __init__(self, db):
        self.cursor_instance = FakeCursor(db)
        self.rolled_back = False
        self.closed = False

    def cursor(self):
        return self.cursor_instance

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


def reader_for(db):
    connections = []

    def factory():
        connection = FakeConnection(db)
        connections.append(connection)
        return connection

    return SqlSnapshotReader(RagMcpConfig(owner_id=OWNER), factory), connections


def expect_error(reader, code):
    with pytest.raises(RagProjectionError) as exc:
        reader.read_snapshot(OWNER)
    assert exc.value.code == code


def mutate_generation(db, **fields):
    generation_id = db["heads"]["knowledge"]["active_generation_id"]
    db["generations"][generation_id].update(fields)


def mutate_artifact(db, **fields):
    generation_id = db["heads"]["knowledge"]["active_generation_id"]
    db["artifacts"][generation_id].update(fields)


def test_read_snapshot_ready_json_uuid_and_sequence():
    db = database()
    reader, connections = reader_for(db)
    snapshot = reader.read_snapshot(OWNER)
    assert snapshot.index_config == {"chunk_size": 500}
    assert snapshot.query_config == {"top_k": 8}
    for kind, artifact in snapshot.artifacts.items():
        assert artifact.generation_id == db["heads"][kind]["active_generation_id"]
        assert artifact.generation_seq == 1234567890123
        assert artifact.embedding_config == embedding_config()
        assert artifact.embedding_fingerprint == embedding_fingerprint(embedding_config())
    assert snapshot.db_embedding_config is None
    assert connections[0].rolled_back and connections[0].closed


@pytest.mark.parametrize(
    ("mutation", "code"),
    [
        (lambda db: db.update(state=None), "rag_rebuild_in_progress"),
        (lambda db: db["state"].update(status="building"), "rag_rebuild_in_progress"),
        (lambda db: db["state"].update(source_digest=None), "rag_rebuild_in_progress"),
        (lambda db: db["heads"].pop("knowledge"), "rag_generation_missing"),
        (lambda db: db["heads"]["knowledge"].update(staging_generation_id=str(uuid4())), "rag_generation_missing"),
        (lambda db: mutate_generation(db, owner_scope_id=str(uuid4())), "rag_generation_scope_mismatch"),
        (lambda db: mutate_generation(db, index_kind="notes"), "rag_generation_scope_mismatch"),
        (lambda db: db["artifacts"].pop(db["heads"]["knowledge"]["active_generation_id"]), "rag_artifact_missing"),
        (lambda db: mutate_artifact(db, receipt="{}"), "rag_artifact_missing"),
        (lambda db: mutate_artifact(db, manifest_digest="b" * 64), "rag_artifact_stale"),
        (lambda db: mutate_generation(db, embedding_fingerprint=None), "rag_config_invalid"),
        (lambda db: mutate_generation(db, embedding_fingerprint=""), "rag_config_invalid"),
        (lambda db: mutate_artifact(db, embedding_config=None), "rag_config_invalid"),
        (lambda db: mutate_artifact(db, embedding_config="[]"), "rag_config_invalid"),
    ],
)
def test_read_snapshot_fails_closed(mutation, code):
    db = database()
    mutation(db)
    reader, _ = reader_for(db)
    expect_error(reader, code)


@pytest.mark.parametrize("field,value", [("revision", 5), ("head_revision", 12), ("cleanup_status", "pending")])
def test_assert_snapshot_current_detects_drift(field, value):
    db = database()
    reader, _ = reader_for(db)
    snapshot = reader.read_snapshot(OWNER)
    if field == "revision":
        db["state"][field] = value
    elif field == "head_revision":
        db["heads"]["knowledge"]["revision"] = value
    else:
        generation_id = db["heads"]["knowledge"]["active_generation_id"]
        db["artifacts"][generation_id][field] = value
    with pytest.raises(RagProjectionError, match="rag_snapshot_changed"):
        reader.assert_snapshot_current(OWNER, snapshot)


def test_static_sql_has_no_write_statements():
    source = Path(__file__).parents[1] / "src/doki_rag_mcp/sql_snapshot.py"
    assert re.search(r"\b(?:INSERT|UPDATE|DELETE|CREATE|DROP|ALTER)\b", source.read_text(), re.IGNORECASE) is None


@pytest.mark.parametrize("value", ["[invalid", "[]"])
def test_invalid_config_json_is_rejected(value):
    db = database()
    db["state"]["index_config"] = value
    reader, _ = reader_for(db)
    expect_error(reader, "rag_config_invalid")


def embedding_row(**overrides):
    return {**user_embedding_row(**overrides).model_dump()}


def test_read_snapshot_includes_user_embedding_row():
    db = database()
    db["embedding_row"] = embedding_row()
    reader, _ = reader_for(db)
    assert reader.read_snapshot(OWNER).db_embedding_config == user_embedding_row()


@pytest.mark.parametrize(
    ("before", "after"),
    [(None, embedding_row()), (embedding_row(), None), (embedding_row(), embedding_row(model_name="bge-m3"))],
)
def test_assert_snapshot_current_detects_user_embedding_drift(before, after):
    db = database()
    db["embedding_row"] = before
    reader, _ = reader_for(db)
    snapshot = reader.read_snapshot(OWNER)
    db["embedding_row"] = after
    with pytest.raises(RagProjectionError, match="rag_snapshot_changed"):
        reader.assert_snapshot_current(OWNER, snapshot)


def test_assert_snapshot_current_accepts_unchanged_user_embedding_row():
    db = database()
    db["embedding_row"] = embedding_row()
    reader, _ = reader_for(db)
    reader.assert_snapshot_current(OWNER, reader.read_snapshot(OWNER))
