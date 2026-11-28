import io
import json
import math

import pytest

from pg_retrieval_eval import embeddings
from pg_retrieval_eval.config import load_settings
from pg_retrieval_eval.embeddings import HashingEmbedder, OpenAIEmbedder, get_embedder


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(64)
    a, b = e.embed_documents(["Overtime is paid", "Overtime is paid"])
    assert a == b
    assert len(a) == 64
    assert math.isclose(sum(x * x for x in a), 1.0, rel_tol=1e-9)
    assert e.embed_query("") != [0.0] * 64  # never the zero vector


def test_get_embedder_unknown_provider(monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "nope")
    with pytest.raises(ValueError):
        get_embedder(load_settings())


def test_openai_embedder_needs_key_from_env(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        OpenAIEmbedder()


def test_openai_embedder_request_shape(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-value-not-a-key")
    seen = {}

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout):
        seen["body"] = json.loads(req.data)
        seen["auth"] = req.get_header("Authorization")
        data = [{"index": i, "embedding": [3.0, 4.0]} for i in range(len(seen["body"]["input"]))]
        return FakeResp(json.dumps({"data": data}).encode())

    monkeypatch.setattr(embeddings.urllib.request, "urlopen", fake_urlopen)
    e = OpenAIEmbedder(dim=2)
    out = e.embed_documents(["a", "b"])
    assert seen["body"] == {"model": "text-embedding-3-small", "input": ["a", "b"], "dimensions": 2}
    assert seen["auth"] == "Bearer test-value-not-a-key"
    assert out == [[0.6, 0.8], [0.6, 0.8]]


def test_corpus_and_gold_are_consistent(corpus, gold):
    ids = {d.id for d in corpus}
    assert 40 <= len(corpus) <= 80
    assert len(gold) >= 30
    for row in gold:
        assert row["relevant"], row["id"]
        assert set(row["relevant"]) <= ids, row["id"]
    assert all(d.title and d.text for d in corpus)
