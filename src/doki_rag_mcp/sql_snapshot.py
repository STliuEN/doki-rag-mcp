"""Read-only MySQL snapshots for user RAG projections."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import pymysql
from pymysql.cursors import DictCursor

from doki_rag_mcp.config import RagMcpConfig
from doki_rag_mcp.errors import RagProjectionError
from doki_rag_mcp.models import ArtifactSnapshot, EmbeddingConfigRecord, UserRagSnapshot

EMBEDDING_CONFIG_QUERY = (
    "SELECT provider, model_type, model_name, base_url, is_active "
    "FROM user_embedding_configs WHERE canonical_user_id = %s"
)


class SqlSnapshotReader:
    def __init__(self, config: RagMcpConfig, connection_factory: Callable[[], Any] | None = None) -> None:
        self.config = config
        self._connection_factory = connection_factory or self._connect

    def _connect(self) -> Any:
        return pymysql.connect(
            host=self.config.mysql_host,
            port=self.config.mysql_port,
            user=self.config.mysql_user,
            password=self.config.mysql_password,
            database=self.config.mysql_database,
            charset="utf8mb4",
            cursorclass=DictCursor,
            autocommit=False,
            connect_timeout=10,
            read_timeout=30,
            write_timeout=30,
        )

    @contextmanager
    def _transaction(self) -> Iterator[Any]:
        connection = None
        try:
            connection = self._connection_factory()
            cursor = connection.cursor()
            cursor.execute("START TRANSACTION READ ONLY")
            yield cursor
        except RagProjectionError:
            raise
        except Exception as exc:
            raise RagProjectionError("rag_sql_unavailable", "MySQL read-only snapshot failed") from exc
        finally:
            if connection is not None:
                try:
                    connection.rollback()
                finally:
                    connection.close()

    @staticmethod
    def _one(cursor: Any, query: str, params: tuple[Any, ...]) -> Any:
        cursor.execute(query, params)
        return cursor.fetchone()

    @staticmethod
    def _json_object(value: Any, label: str) -> dict[str, Any]:
        try:
            parsed = json.loads(value) if isinstance(value, str) else value
        except (TypeError, ValueError) as exc:
            raise RagProjectionError("rag_config_invalid", f"Invalid {label}") from exc
        if not isinstance(parsed, dict):
            raise RagProjectionError("rag_config_invalid", f"Invalid {label}")
        return parsed

    def _embedding_config(self, cursor: Any, owner_id: str) -> EmbeddingConfigRecord | None:
        row = self._one(cursor, EMBEDDING_CONFIG_QUERY, (owner_id,))
        return EmbeddingConfigRecord(**row) if row else None

    def read_snapshot(self, owner_id: str) -> UserRagSnapshot:
        try:
            with self._transaction() as cursor:
                state = self._one(cursor, "SELECT * FROM rag_user_states WHERE user_id = %s", (owner_id,))
                if not state or state.get("status") != "ready" or not state.get("source_digest"):
                    raise RagProjectionError("rag_rebuild_in_progress")
                index_config = self._json_object(state.get("index_config"), "index_config")
                query_config = self._json_object(state.get("query_config"), "query_config")

                embedding_config = self._embedding_config(cursor, owner_id)
                artifacts: dict[str, ArtifactSnapshot] = {}
                for kind in ("knowledge", "notes"):
                    head = self._one(
                        cursor,
                        "SELECT active_generation_id, staging_generation_id, revision "
                        "FROM rag_generation_heads WHERE owner_scope_type = 'user' "
                        "AND owner_scope_id = %s AND index_kind = %s",
                        (owner_id, kind),
                    )
                    if (
                        not head
                        or head.get("active_generation_id") is None
                        or head.get("staging_generation_id") is not None
                    ):
                        raise RagProjectionError("rag_generation_missing")
                    generation_id = str(head["active_generation_id"])
                    generation = self._one(cursor, "SELECT * FROM rag_generations WHERE id = %s", (generation_id,))
                    if (
                        not generation
                        or generation.get("status") != "ready"
                        or generation.get("owner_scope_type") != "user"
                        or str(generation.get("owner_scope_id")) != owner_id
                        or generation.get("index_kind") != kind
                    ):
                        raise RagProjectionError("rag_generation_scope_mismatch")
                    fingerprint = generation.get("embedding_fingerprint")
                    if not isinstance(fingerprint, str) or not fingerprint:
                        raise RagProjectionError("rag_config_invalid", "Missing embedding_fingerprint")
                    artifact = self._one(
                        cursor,
                        "SELECT * FROM rag_artifacts WHERE generation_id = %s",
                        (generation_id,),
                    )
                    receipt_value = artifact.get("receipt") if artifact else None
                    try:
                        receipt = json.loads(receipt_value) if isinstance(receipt_value, str) else receipt_value
                    except (TypeError, ValueError):
                        receipt = None
                    if (
                        not artifact
                        or artifact.get("cleanup_status") != "retained"
                        or not isinstance(receipt, dict)
                        or not receipt
                    ):
                        raise RagProjectionError("rag_artifact_missing")
                    if artifact.get("manifest_digest") != state["source_digest"]:
                        raise RagProjectionError("rag_artifact_stale")
                    artifacts[kind] = ArtifactSnapshot(
                        index_kind=kind,
                        generation_id=str(generation["id"]),
                        generation_seq=int(generation["generation"]),
                        head_revision=int(head["revision"]),
                        collection_name=artifact["collection_name"],
                        manifest_digest=artifact["manifest_digest"],
                        embedding_fingerprint=fingerprint,
                        embedding_config=self._json_object(artifact.get("embedding_config"), "embedding_config"),
                        receipt=receipt,
                        chunk_count=int(artifact["chunk_count"]),
                        cleanup_status=artifact["cleanup_status"],
                    )
                return UserRagSnapshot(
                    owner_id=owner_id,
                    status=state["status"],
                    revision=int(state["revision"]),
                    query_revision=int(state["query_revision"]),
                    source_digest=state["source_digest"],
                    index_config=index_config,
                    query_config=query_config,
                    artifacts=artifacts,
                    db_embedding_config=embedding_config,
                )
        except RagProjectionError:
            raise
        except Exception as exc:
            raise RagProjectionError("rag_sql_unavailable", "MySQL read-only snapshot failed") from exc

    def assert_snapshot_current(self, owner_id: str, snapshot: UserRagSnapshot) -> None:
        try:
            if owner_id != snapshot.owner_id:
                raise RagProjectionError("rag_snapshot_changed")
            with self._transaction() as cursor:
                state = self._one(
                    cursor,
                    "SELECT status, revision, query_revision, source_digest FROM rag_user_states WHERE user_id = %s",
                    (owner_id,),
                )
                if not state or state.get("status") != "ready":
                    raise RagProjectionError("rag_snapshot_changed")
                if any(
                    state.get(field) != expected
                    for field, expected in (
                        ("revision", snapshot.revision),
                        ("query_revision", snapshot.query_revision),
                        ("source_digest", snapshot.source_digest),
                    )
                ):
                    raise RagProjectionError("rag_snapshot_changed")
                if self._embedding_config(cursor, owner_id) != snapshot.db_embedding_config:
                    raise RagProjectionError("rag_snapshot_changed")
                for kind, previous in snapshot.artifacts.items():
                    head = self._one(
                        cursor,
                        "SELECT active_generation_id, staging_generation_id, revision "
                        "FROM rag_generation_heads WHERE owner_scope_type = 'user' "
                        "AND owner_scope_id = %s AND index_kind = %s",
                        (owner_id, kind),
                    )
                    if (
                        not head
                        or str(head.get("active_generation_id")) != previous.generation_id
                        or head.get("staging_generation_id") is not None
                        or head.get("revision") != previous.head_revision
                    ):
                        raise RagProjectionError("rag_snapshot_changed")
                    artifact = self._one(
                        cursor,
                        "SELECT cleanup_status, manifest_digest FROM rag_artifacts WHERE generation_id = %s",
                        (previous.generation_id,),
                    )
                    if (
                        not artifact
                        or artifact.get("cleanup_status") != "retained"
                        or artifact.get("manifest_digest") != state.get("source_digest")
                    ):
                        raise RagProjectionError("rag_snapshot_changed")
        except RagProjectionError:
            raise
        except Exception as exc:
            raise RagProjectionError("rag_sql_unavailable", "MySQL snapshot validation failed") from exc

    def ping(self) -> dict[str, object]:
        try:
            with self._transaction() as cursor:
                cursor.execute("SELECT 1")
                cursor.fetchone()
            return {
                "ok": True,
                "host": self.config.mysql_host,
                "port": self.config.mysql_port,
                "database": self.config.mysql_database,
            }
        except Exception as exc:
            detail = exc.detail if isinstance(exc, RagProjectionError) else "MySQL connection failed"
            return {"ok": False, "error": detail}
