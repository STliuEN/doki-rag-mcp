from __future__ import annotations

import inspect
import json
from uuid import uuid4

import pytest

from doki_rag_mcp.cli import main
from doki_rag_mcp.config import RagMcpConfig
from doki_rag_mcp.models import ArtifactSnapshot, UserRagSnapshot
from doki_rag_mcp.retrieval import HybridRagService
from doki_rag_mcp.server import create_mcp_server

OWNER = str(uuid4())


class Sql:
    def __init__(self):
        self.snapshot = UserRagSnapshot(
            owner_id=OWNER, status="ready", revision=1, query_revision=1, source_digest="d",
            artifacts={kind: ArtifactSnapshot(
                index_kind=kind, generation_id=str(uuid4()), generation_seq=1, head_revision=1,
                collection_name=f"{kind}-collection", manifest_digest="d", chunk_count=0,
            ) for kind in ("knowledge", "notes")},
        )

    def read_snapshot(self, owner):
        return self.snapshot

    def assert_snapshot_current(self, owner, snapshot):
        return None

    def ping(self):
        return {"ok": True}


class Chroma:
    def list_sources(self, owner, artifacts, **kwargs):
        return 0, []

    def get_source_chunks(self, *args, **kwargs):
        return "Doc", "knowledge", 0, []

    def inspect_collections(self, owner, artifacts):
        return {kind: {"available": True, "count": 0} for kind in artifacts}


class Embed:
    def embed_query(self, query):
        raise AssertionError("empty fixture should not embed")


class Chat:
    def complete(self, *args, **kwargs):
        return "unused"


@pytest.fixture
def mcp_server():
    config = RagMcpConfig(owner_id=OWNER)
    service = HybridRagService(
        config, sql_reader=Sql(), chroma_reader=Chroma(), embedding_client=Embed(), chat_client=Chat()
    )
    return create_mcp_server(config, service=service)


@pytest.mark.asyncio
async def test_registered_tool_contracts_and_offline_calls(mcp_server):
    tools = await mcp_server.list_tools()
    expected_names = {
        "rag_search", "rag_list_sources", "rag_get_source_chunks", "rag_search_and_summarize", "rag_status"
    }
    assert {tool.name for tool in tools} == expected_names
    for tool in tools:
        annotations = tool.annotations.model_dump(by_alias=True)
        assert annotations["readOnlyHint"] is True
        assert annotations["destructiveHint"] is False
        assert annotations["openWorldHint"] is False
        schema = getattr(tool, "inputSchema", getattr(tool, "input_schema", {}))
        assert "user_id" not in schema["properties"]
        assert "owner_id" not in schema["properties"]
        assert "user_id" not in inspect.signature(mcp_server._tool_manager._tools[tool.name].fn).parameters
        assert "owner_id" not in inspect.signature(mcp_server._tool_manager._tools[tool.name].fn).parameters

    required = {
        "rag_search": {"status", "degraded_reason", "query", "retrieval_query", "hits", "generation", "timing_ms"},
        "rag_list_sources": {"status", "degraded_reason", "total", "sources", "generation"},
        "rag_get_source_chunks": {
            "status", "degraded_reason", "source_id", "title", "index_kind", "total_chunks", "chunks"
        },
        "rag_search_and_summarize": {"status", "degraded_reason", "query", "summary", "hits", "generation"},
        "rag_status": {"status", "degraded_reason", "owner_configured", "mysql", "chroma", "embedding", "generations"},
    }
    arguments = {
        "rag_search": {"query": "search"},
        "rag_list_sources": {},
        "rag_get_source_chunks": {"source_id": "doc"},
        "rag_search_and_summarize": {"query": "summarize"},
        "rag_status": {},
    }
    for name in expected_names:
        result = await mcp_server.call_tool(name, arguments[name])
        structured = getattr(result, "structuredContent", getattr(result, "structured_content", None))
        payload = (
            structured
            if structured is not None
            else json.loads(result.content[0].text)
        )
        assert required[name].issubset(payload)
        assert payload["status"] == "ready"


def test_cli_rejects_non_loopback_http(capsys):
    assert main(["--transport", "streamable-http", "--host", "0.0.0.0"]) != 0
    assert "loopback" in capsys.readouterr().err
