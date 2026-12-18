"""
embeddings.py
-------------
Thin wrapper around the OpenAI embeddings endpoint. This is the only
place in the project that talks to the embeddings API - everything
else just calls `embed_texts` / `embed_query`.
"""

from __future__ import annotations

import os
from typing import List

import numpy as np
from openai import OpenAI

_DEFAULT_MODEL = "text-embedding-3-small"


def _client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL") or None
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to your .env file (see .env.example)."
        )
    return OpenAI(api_key=api_key, base_url=base_url)


def embedding_model_name() -> str:
    return os.environ.get("EMBEDDING_MODEL", _DEFAULT_MODEL)


def embed_texts(texts: List[str], batch_size: int = 64) -> np.ndarray:
    """
    Embed a list of strings and return an (N, D) numpy array.
    Batches requests so a large document doesn't hit request-size limits.
    """
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    client = _client()
    model = embedding_model_name()
    vectors: List[List[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        response = client.embeddings.create(model=model, input=batch)
        # The API returns embeddings in the same order as the input.
        vectors.extend(item.embedding for item in response.data)

    return np.array(vectors, dtype=np.float32)


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string, returning a 1D vector."""
    return embed_texts([query])[0]
