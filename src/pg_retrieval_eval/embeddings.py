"""Embedding providers behind one small interface.

``local``   sentence-transformers model on your own machine (default, no key).
``openai``  OpenAI embeddings API; the key is read from OPENAI_API_KEY only.
``hashing`` deterministic bag of words hashing, for fast tests with no model.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request
from typing import Protocol, Sequence

from .config import DEFAULT_LOCAL_MODEL, Settings


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _l2_normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


class LocalEmbedder:
    """Runs a sentence-transformers model locally. Vectors are L2 normalised."""

    def __init__(self, model_name: str = DEFAULT_LOCAL_MODEL, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device="cpu")
        self.name = f"local:{model_name}"
        get_dim = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension"
        )
        self.dim = int(get_dim())
        self._batch_size = batch_size

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        arr = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [row.tolist() for row in arr]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class OpenAIEmbedder:
    """OpenAI embeddings over HTTPS with the standard library only.

    The ``dimensions`` parameter lets text-embedding-3 models return vectors of
    the same size as the local model, so the same table shape can be used.
    """

    URL = "https://api.openai.com/v1/embeddings"

    def __init__(self, model_name: str = "text-embedding-3-small", dim: int = 384, timeout: float = 60.0):
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("EMBED_PROVIDER=openai needs OPENAI_API_KEY set in the environment")
        self._key = key
        self._model_name = model_name
        self.name = f"openai:{model_name}:{dim}"
        self.dim = dim
        self._timeout = timeout

    def _post(self, texts: list[str]) -> list[list[float]]:
        body = json.dumps({"model": self._model_name, "input": texts, "dimensions": self.dim}).encode()
        req = urllib.request.Request(
            self.URL,
            data=body,
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = sorted(payload["data"], key=lambda r: r["index"])
        return [_l2_normalise([float(x) for x in r["embedding"]]) for r in rows]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        texts = list(texts)
        for i in range(0, len(texts), 256):
            out.extend(self._post(texts[i : i + 256]))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._post([text])[0]


_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    """Feature hashing of lower cased word tokens. No semantics, but stable and fast."""

    def __init__(self, dim: int = 384):
        self.name = f"hashing:{dim}"
        self.dim = dim

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in _TOKEN.findall(text.lower()):
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        if not any(vec):
            vec[0] = 1.0  # pgvector cosine distance needs a non zero vector
        return _l2_normalise(vec)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._one(text)


def get_embedder(settings: Settings) -> Embedder:
    provider = settings.embed_provider
    if provider == "local":
        return LocalEmbedder(settings.embed_model or DEFAULT_LOCAL_MODEL)
    if provider == "openai":
        return OpenAIEmbedder(settings.embed_model or "text-embedding-3-small", dim=settings.embed_dim)
    if provider == "hashing":
        return HashingEmbedder(settings.embed_dim)
    raise ValueError(f"Unknown EMBED_PROVIDER {provider!r}; use local, openai or hashing")
