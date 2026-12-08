import json

import httpx
import pytest

from doki_rag_mcp.clients import (
    OllamaEmbeddingClient,
    OpenAICompatibleChatClient,
    OpenAICompatibleEmbeddingClient,
)
from doki_rag_mcp.errors import RagProjectionError
from doki_rag_mcp.models import SearchHit
from doki_rag_mcp.reranker import LocalCrossEncoderReranker


def response(request, payload, status=200):
    return httpx.Response(status, json=payload, request=request)


def test_loopback_disables_proxy_and_external_url_keeps_it():
    local = OpenAICompatibleEmbeddingClient(
        "http://localhost/v1", "m", transport=httpx.MockTransport(lambda r: response(r, {"data": []}))
    )
    remote = OpenAICompatibleEmbeddingClient(
        "https://example.test/v1", "m", transport=httpx.MockTransport(lambda r: response(r, {"data": []}))
    )
    assert local.http._trust_env is False
    assert remote.http._trust_env is True


def test_openai_embedding_batches_sorts_and_omits_empty_auth():
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append((body, request.headers.get("Authorization")))
        return response(
            request, {"data": [{"index": i, "embedding": [float(i + 1)]} for i in reversed(range(len(body["input"])))]}
        )

    client = OpenAICompatibleEmbeddingClient(
        "http://127.0.0.1/v1/", "m", batch_size=2, dimensions=3, transport=httpx.MockTransport(handler)
    )
    assert client.embed_texts(["a", "b", "c"]) == [[1.0], [2.0], [1.0]]
    assert [item[0]["input"] for item in seen] == [["a", "b"], ["c"]]
    assert all(item[0]["dimensions"] == 3 and item[1] is None for item in seen)


@pytest.mark.parametrize("index", [True, False])
def test_openai_embedding_rejects_bool_indexes(index):
    client = OpenAICompatibleEmbeddingClient(
        "http://localhost",
        "m",
        transport=httpx.MockTransport(lambda r: response(r, {"data": [{"index": index, "embedding": [1]}]})),
    )
    with pytest.raises(RagProjectionError) as error:
        client.embed_texts(["x"])
    assert error.value.code == "rag_embedding_unavailable"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_openai_embedding_rejects_nonfinite_vectors(value):
    client = OpenAICompatibleEmbeddingClient(
        "http://localhost",
        "m",
        transport=httpx.MockTransport(lambda r: response(r, {"data": [{"index": 0, "embedding": [value]}]})),
    )
    with pytest.raises(RagProjectionError) as error:
        client.embed_query("x")
    assert error.value.code == "rag_embedding_unavailable"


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

