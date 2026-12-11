import json

import httpx
import pytest
from factories import BASE_URL, MODEL_NAME, embedding_config

from doki_rag_mcp.clients import OllamaEmbeddingClient, OpenAICompatibleChatClient, build_embedding_client
from doki_rag_mcp.config import RagMcpConfig
from doki_rag_mcp.errors import RagProjectionError
from doki_rag_mcp.models import EmbeddingIdentity, SearchHit
from doki_rag_mcp.reranker import LocalCrossEncoderReranker


def response(request, payload, status=200):
    return httpx.Response(status, json=payload, request=request)


def test_loopback_disables_proxy_and_external_url_keeps_it():
    local = OllamaEmbeddingClient(
        "http://localhost:11434", "m", transport=httpx.MockTransport(lambda r: response(r, {"embeddings": []}))
    )
    remote = OllamaEmbeddingClient(
        "https://example.test", "m", transport=httpx.MockTransport(lambda r: response(r, {"embeddings": []}))
    )
    assert local.http._trust_env is False
    assert remote.http._trust_env is True


def test_config_ignores_legacy_embedding_environment():
    config = RagMcpConfig.from_env(
        {
            "EMBED_MODEL_TYPE": "OPENAI_COMPATIBLE",
            "OPENAI_COMPATIBLE_EMBED_MODEL_NAME": "Qwen3-Embedding-0.6B",
            "OLLAMA_BASE_URL": "http://elsewhere:11434",
            "DOKI_RAG_EMBED_TIMEOUT_SECONDS": "7",
            "OPENAI_COMPATIBLE_TIMEOUT_SECONDS": "9",
        },
        load_dotenv_file=False,
    )
    assert config.embed_timeout_seconds == 7.0
    assert config.llm_timeout_seconds == 9.0
    assert not {name for name in RagMcpConfig.model_fields if name.startswith("embed_")} - {"embed_timeout_seconds"}
    assert "ollama_base_url" not in RagMcpConfig.model_fields


def test_build_embedding_client_uses_recorded_identity():
    seen = []

    def handler(request):
        seen.append((str(request.url), json.loads(request.content)))
        return response(request, {"embeddings": [[0.5, 0.25, 0.125]]})

    identity = EmbeddingIdentity.model_validate(embedding_config())
    client = build_embedding_client(identity, timeout_seconds=5, transport=httpx.MockTransport(handler))
    assert client.embed_query("query") == [0.5, 0.25, 0.125]
    assert seen == [(f"{BASE_URL}/api/embed", {"model": MODEL_NAME, "input": ["query"]})]
    assert client.http.timeout.read == 5


def test_build_embedding_client_rejects_unsupported_provider():
    identity = EmbeddingIdentity.model_validate(embedding_config(provider="openai_compatible"))
    with pytest.raises(RagProjectionError) as error:
        build_embedding_client(identity, timeout_seconds=5)
    assert error.value.code == "rag_embedding_unavailable"


def tags_client(model, payload=None, status=200):
    body = payload if payload is not None else {"models": [
        {"name": "other:latest", "digest": "x" * 64},
        {"name": "m:latest", "digest": "a" * 64},
        {"name": "m:latest", "digest": "b" * 64},
    ]}
    return OllamaEmbeddingClient(
        "http://localhost:11434", model, transport=httpx.MockTransport(lambda r: response(r, body, status))
    )


def test_verify_model_digest_accepts_exact_or_latest_name_first_match():
    tags_client("m").verify_model_digest("a" * 64)
    tags_client("m:latest").verify_model_digest("a" * 64)


@pytest.mark.parametrize(
    ("client", "expected_digest", "code"),
    [
        pytest.param(tags_client("m"), "b" * 64, "rag_embedding_changed", id="digest-differs-from-first-match"),
        pytest.param(tags_client("missing"), "a" * 64, "rag_embedding_unavailable", id="model-not-installed"),
        pytest.param(tags_client("m", {"models": "broken"}), "a" * 64, "rag_embedding_unavailable", id="bad-list"),
        pytest.param(tags_client("m", {}), "a" * 64, "rag_embedding_unavailable", id="no-models-key"),
        pytest.param(tags_client("m", {}, 503), "a" * 64, "rag_embedding_unavailable", id="http-error"),
    ],
)
def test_verify_model_digest_fails_closed(client, expected_digest, code):
    with pytest.raises(RagProjectionError) as error:
        client.verify_model_digest(expected_digest)
    assert error.value.code == code


def test_ollama_embedding_success_and_error_mapping():
    client = OllamaEmbeddingClient(
        "http://localhost:11434", "m", transport=httpx.MockTransport(lambda r: response(r, {"embeddings": [[1, 2]]}))
    )
    assert client.embed_query("x") == [1.0, 2.0]
    broken = OllamaEmbeddingClient(
        "http://localhost", "m", transport=httpx.MockTransport(lambda r: response(r, {}, 503))
    )
    with pytest.raises(RagProjectionError) as error:
        broken.embed_query("x")
    assert error.value.code == "rag_embedding_unavailable"


def test_chat_success_and_error_mapping_and_empty_auth():
    def handler(request):
        assert request.headers.get("Authorization") is None
        return response(request, {"choices": [{"message": {"content": "ok"}}]})

    client = OpenAICompatibleChatClient("http://localhost/v1", "m", transport=httpx.MockTransport(handler))
    assert client.complete("sys", "user") == "ok"
    broken = OpenAICompatibleChatClient(
        "http://localhost", "m", transport=httpx.MockTransport(lambda r: response(r, {}, 500))
    )
    with pytest.raises(RagProjectionError) as error:
        broken.complete("sys", "user")
    assert error.value.code == "rag_llm_unavailable"


def make_hit(text, score):
    return SearchHit(
        chunk_id=text,
        source_id="s",
        title=text,
        index_kind="knowledge",
        position=0,
        page=1,
        score=score,
        text=text,
        source_digest="d",
    )


def test_reranker_missing_path_and_scorer_reorders():
    with pytest.raises(RagProjectionError) as error:
        LocalCrossEncoderReranker("missing-model-path").rerank("q", [make_hit("a", 0)])
    assert error.value.code == "rag_reranker_unavailable"
    reranker = LocalCrossEncoderReranker("", scorer=lambda query, texts: [0.1, 0.9])
    result = reranker.rerank("q", [make_hit("a", 0), make_hit("b", 0)])
    assert [hit.text for hit in result] == ["b", "a"]
    assert [hit.score for hit in result] == [0.9, 0.1]

