"""Contract validation tests for doki-rag-mcp frozen JSON schemas and W1 models."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from doki_rag_mcp.config import RagMcpConfig, is_loopback_host, is_loopback_url
from doki_rag_mcp.errors import VALID_ERROR_CODES, RagProjectionError
from doki_rag_mcp.models import (
    RagGetSourceChunksResponse,
    RagListSourcesResponse,
    RagSearchAndSummarizeResponse,
    RagSearchResponse,
    RagStatusResponse,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STORAGE_CONTRACT_PATH = REPO_ROOT / "contracts" / "rag_projection_storage_v1.json"
MCP_TOOLS_CONTRACT_PATH = REPO_ROOT / "contracts" / "mcp_tools_v1.json"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_storage_contract_error_codes_match_implementation() -> None:
    contract = _load_json(STORAGE_CONTRACT_PATH)
    assert contract["access_mode"] == "read_only"
    assert set(contract["error_codes"]) == set(VALID_ERROR_CODES)
    assert set(contract["mysql"]["required_tables"].keys()) == {
        "rag_user_states",
        "rag_generation_heads",
        "rag_generations",
        "rag_artifacts",
        "user_embedding_configs",
    }
    assert "rag_generations.id" in contract["generation_id_mapping"]["chroma_generation_value"]


def test_mcp_tools_contract_defines_five_readonly_tools_without_user_id() -> None:
    contract = _load_json(MCP_TOOLS_CONTRACT_PATH)
    tools = contract["tools"]
    names = [tool["name"] for tool in tools]
    assert names == [
        "rag_search",
        "rag_list_sources",
        "rag_get_source_chunks",
        "rag_search_and_summarize",
        "rag_status",
    ]
    for tool in tools:
        assert tool["annotations"]["readOnlyHint"] is True
        assert tool["annotations"]["destructiveHint"] is False
        props = tool["input_schema"]["properties"]
        assert "user_id" not in props
        assert "owner_id" not in props


def test_degraded_responses_satisfy_contract_required_keys() -> None:
    contract = _load_json(MCP_TOOLS_CONTRACT_PATH)
    by_name = {tool["name"]: tool for tool in contract["tools"]}

    samples = {
        "rag_search": RagSearchResponse.degraded(query="hello", reason="rag_rebuild_in_progress").model_dump(),
        "rag_list_sources": RagListSourcesResponse.degraded(reason="rag_rebuild_in_progress").model_dump(),
        "rag_get_source_chunks": RagGetSourceChunksResponse.degraded(
            source_id="doc-1", reason="rag_source_not_found"
        ).model_dump(),
        "rag_search_and_summarize": RagSearchAndSummarizeResponse.degraded(
            query="hello", reason="rag_llm_unavailable"
        ).model_dump(),
        "rag_status": RagStatusResponse(
            status="degraded",
            degraded_reason="rag_owner_missing",
            owner_configured=False,
            mysql={"ok": False},
            chroma={"ok": False},
            embedding={},
            generations={},
        ).model_dump(),
    }

    for name, payload in samples.items():
        required = set(by_name[name]["output_schema"]["required"])
        assert required.issubset(payload.keys()), f"{name} missing keys: {required - set(payload.keys())}"
        assert payload["status"] == "degraded"
        assert payload["degraded_reason"] in VALID_ERROR_CODES


def test_error_rejects_unknown_code() -> None:
    err = RagProjectionError("rag_snapshot_changed", "revision drifted")
    assert err.code == "rag_snapshot_changed"
    with pytest.raises(ValueError):
        RagProjectionError("not_a_real_code")


def test_config_loopback_and_redaction() -> None:
    assert is_loopback_host("127.0.0.1")
    assert is_loopback_host("localhost")
    assert is_loopback_host("::1")
    assert not is_loopback_host("0.0.0.0")
    assert is_loopback_url("http://127.0.0.1:8088/v1")
    assert not is_loopback_url("https://api.example.com/v1")

    cfg = RagMcpConfig.from_env(
        {
            "DOKI_RAG_OWNER_ID": "11111111-2222-3333-4444-555555555555",
            "OPENAI_COMPATIBLE_EMBED_API_KEY": "secret-token",
        },
        load_dotenv_file=False,
    )
    summary = cfg.public_embedding_summary()
    assert summary["api_key_configured"] is True
    assert "secret-token" not in json.dumps(summary)
