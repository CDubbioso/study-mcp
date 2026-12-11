"""Embedding models behind one small interface, so search and tests don't care which one runs."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, query: str) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.clip(norms, 1e-9, None)).astype(np.float32)


class FastEmbedder:
    """Local ONNX model through fastembed. Free, runs on CPU, downloads the model once (~130 MB)."""

    def __init__(self, model: str = DEFAULT_MODEL):
        from fastembed import TextEmbedding

        self.name = model
        self._model = TextEmbedding(model)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.array(list(self._model.passage_embed(texts, batch_size=64))))

    def embed_query(self, query: str) -> np.ndarray:
        return _normalise(np.array(list(self._model.query_embed([query]))))[0]


class HashEmbedder:
    """Bag-of-words hashing. No model, no download: only for tests."""

    name = "hash"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.array([self._vec(t) for t in texts]))

    def embed_query(self, query: str) -> np.ndarray:
        return _normalise(np.array([self._vec(query)]))[0]


def get_embedder(name: str = DEFAULT_MODEL) -> Embedder:
    return HashEmbedder() if name == "hash" else FastEmbedder(name)
