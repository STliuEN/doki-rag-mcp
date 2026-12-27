from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest
from factories import (
    DIMENSION,
    MODEL_DIGEST,
    MODEL_NAME,
    embedding_config,
    make_artifact,
    make_snapshot,
    user_embedding_row,
)

from doki_rag_mcp.embedding_identity import (
    EMBEDDING_CONFIG_KEYS,
    SUPPORTED_VALUES,
    embedding_fingerprint,
    resolve_embedding_identity,
)
from doki_rag_mcp.errors import RagProjectionError

OWNER = str(uuid4())
CONTRACT = json.loads(
    (Path(__file__).resolve().parents[1] / "contracts" / "rag_projection_storage_v1.json").read_text(encoding="utf-8")
)


def both(config):
    return make_snapshot(
        OWNER, knowledge=make_artifact("knowledge", config=config), notes=make_artifact("notes", config=config)
    )


def without(key):
    config = embedding_config()
    config.pop(key)
    return config


def test_fingerprint_matches_contract_test_vector():
    vector = CONTRACT["query_embedding"]["fingerprint"]["test_vector"]
    assert embedding_fingerprint(vector["embedding_config"]) == vector["fingerprint"]


def test_implementation_constants_match_contract():
    rules = CONTRACT["query_embedding"]
    assert CONTRACT["contract_version"] == "1.1.0"
    assert set(rules["embedding_config_keys"]) == EMBEDDING_CONFIG_KEYS
    assert {key: set(values) for key, values in rules["supported_values"].items()} == {
        key: set(values) for key, values in SUPPORTED_VALUES.items()
    }
    assert {check["error_code"] for check in rules["read_side_checks"]} <= set(CONTRACT["error_codes"])


def test_resolves_identity_from_artifact_records():
    identity = resolve_embedding_identity(make_snapshot(OWNER, db_embedding_config=user_embedding_row()))
    assert identity.model_name == MODEL_NAME
    assert identity.model_digest == MODEL_DIGEST
    assert identity.dimension == DIMENSION


def test_provider_and_model_type_are_case_insensitive():
    identity = resolve_embedding_identity(both(embedding_config(provider="Ollama", model_type="OLLAMA")))
    assert identity.provider == "Ollama"


@pytest.mark.parametrize(
    ("build", "code"),
    [
        pytest.param(
            lambda: make_snapshot(OWNER, knowledge=make_artifact(
                "knowledge", config=embedding_config(model_name="other"),
                fingerprint=embedding_fingerprint(embedding_config()),
            )),
            "rag_embedding_changed", id="config-does-not-match-generation-fingerprint",
        ),
        pytest.param(
            lambda: make_snapshot(
                OWNER, knowledge=make_artifact("knowledge", config=embedding_config(model_name="other"))
            ),
            "rag_embedding_changed", id="knowledge-and-notes-differ",
        ),
        pytest.param(lambda: both(without("preprocessing")), "rag_config_invalid", id="missing-key"),
        pytest.param(lambda: both(embedding_config(extra="x")), "rag_config_invalid", id="extra-key"),
        pytest.param(lambda: both(embedding_config(dimension=True)), "rag_config_invalid", id="bool-dimension"),
        pytest.param(lambda: both(embedding_config(dimension="3")), "rag_config_invalid", id="string-dimension"),
        pytest.param(lambda: both(embedding_config(dimension=0)), "rag_config_invalid", id="zero-dimension"),
        pytest.param(lambda: both(embedding_config(model_name="")), "rag_config_invalid", id="empty-model-name"),
        pytest.param(lambda: both(embedding_config(model_digest="")), "rag_config_invalid", id="empty-digest"),
        pytest.param(
            lambda: both(embedding_config(provider="openai_compatible")), "rag_embedding_unavailable", id="provider"
        ),
        pytest.param(lambda: both(embedding_config(model_type="aliyun")), "rag_embedding_unavailable", id="model-type"),
        pytest.param(
            lambda: both(embedding_config(normalization="l2")), "rag_embedding_unavailable", id="normalization"
        ),
        pytest.param(
            lambda: both(embedding_config(preprocessing="e5-text-v2")), "rag_embedding_unavailable", id="preprocessing"
        ),
        pytest.param(
            lambda: make_snapshot(OWNER, knowledge=make_artifact("knowledge", receipt={"chunk_count": 2})),
            "rag_artifact_missing", id="receipt-without-dimension",
        ),
        pytest.param(
            lambda: make_snapshot(OWNER, knowledge=make_artifact("knowledge", receipt={"dimension": True})),
            "rag_artifact_missing", id="receipt-bool-dimension",
        ),
        pytest.param(
            lambda: make_snapshot(OWNER, notes=make_artifact("notes", receipt={"dimension": DIMENSION + 1})),
            "rag_embedding_dimension_mismatch", id="receipt-dimension-differs",
        ),
        pytest.param(
            lambda: make_snapshot(OWNER, notes=make_artifact("notes", receipt={
                "dimension": DIMENSION, "embedding_config": embedding_config(model_name="other"),
            })),
            "rag_embedding_changed", id="receipt-config-differs",
        ),
        pytest.param(
            lambda: make_snapshot(OWNER, db_embedding_config=user_embedding_row(model_name="bge-m3")),
            "rag_embedding_changed", id="user-config-model-changed",
        ),
        pytest.param(
            lambda: make_snapshot(OWNER, db_embedding_config=user_embedding_row(base_url="http://localhost:11434")),
            "rag_embedding_changed", id="user-config-base-url-changed",
        ),
    ],
)
def test_inconsistent_or_unsupported_records_fail_closed(build, code):
    with pytest.raises(RagProjectionError) as error:
        resolve_embedding_identity(build())
    assert error.value.code == code
