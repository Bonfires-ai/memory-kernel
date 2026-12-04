"""``kg_writer.VoyageEmbedder``: Voyage's voyage-4 through OpenRouter's embeddings endpoint (kernel 2.2). The HTTP
client is stood in (``httpx.MockTransport``); nothing is sent."""

from __future__ import annotations

import json

import httpx
import pytest

from memory_kernel.graph.kg_writer import KEY_EMBED_DIM, KEY_EMBED_MODEL, VoyageEmbedder

_CLIENT = httpx.Client


def embedder(monkeypatch, handler, **kw) -> VoyageEmbedder:
    monkeypatch.setattr(
        httpx, "Client", lambda **opts: _CLIENT(transport=httpx.MockTransport(handler), trust_env=False, **opts)
    )
    monkeypatch.setattr("time.sleep", lambda _s: None)
    return VoyageEmbedder("the-key", **kw)


def reply(texts: list[str], **extra) -> dict:
    rows = [{"index": i, "embedding": [float(len(t))] * 2} for i, t in enumerate(texts)]
    return {"data": list(reversed(rows)), "usage": {"prompt_tokens": 7, "total_tokens": 7}, **extra}


def test_the_pinned_model_is_voyage_4():
    assert (KEY_EMBED_MODEL, KEY_EMBED_DIM) == ("voyage-4", 1024)


def test_a_request_goes_to_openrouter_with_the_model_as_it_lists_it(monkeypatch):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=reply(json.loads(request.content)["input"]))

    emb = embedder(monkeypatch, handler)
    assert emb(["a", "bbb"]) == [[1.0, 1.0], [3.0, 3.0]]  # in the order sent, whatever order the reply holds
    assert str(seen[0].url) == "https://openrouter.ai/api/v1/embeddings"
    assert seen[0].headers["authorization"] == "Bearer the-key"
    assert json.loads(seen[0].content) == {"input": ["a", "bbb"], "model": "mongodb/voyage-4", "input_type": "document"}
    assert (emb.model, emb.name, emb.tokens, emb.requests) == ("voyage-4", "voyage/voyage-4", 7, 1)


def test_the_input_type_is_sent_as_given_and_left_out_when_none(monkeypatch):
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=reply(bodies[-1]["input"]))

    embedder(monkeypatch, handler, input_type="query")(["q"])
    embedder(monkeypatch, handler, input_type=None)(["q"])
    assert bodies[0]["input_type"] == "query" and "input_type" not in bodies[1]


def test_a_busy_provider_is_tried_again_and_a_refused_key_is_not(monkeypatch):
    statuses = [429, 503, 200]

    def busy(request: httpx.Request) -> httpx.Response:
        status = statuses.pop(0)
        return httpx.Response(status, json=reply(["a"]) if status == 200 else {})

    emb = embedder(monkeypatch, busy)
    assert emb(["a"]) == [[1.0, 1.0]] and emb.requests == 1 and statuses == []

    calls: list[int] = []

    def refused(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(403, json={"error": {"message": "no"}})

    with pytest.raises(httpx.HTTPStatusError):
        embedder(monkeypatch, refused)(["a"])
    assert len(calls) == 1


def test_an_error_document_or_a_short_reply_is_an_error_not_vectors(monkeypatch):
    def error(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": {"code": 404, "message": "No endpoints found"}})

    with pytest.raises(RuntimeError, match="404 No endpoints found"):
        embedder(monkeypatch, error)(["a"])

    def short(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=reply(["a"]))

    with pytest.raises(RuntimeError, match="1 vectors for 2 texts"):
        embedder(monkeypatch, short)(["a", "b"])
