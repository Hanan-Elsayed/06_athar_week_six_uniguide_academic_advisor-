"""
retrieval.py
------------
A small, hand-written in-memory vector store + cosine-similarity
search. No vector database framework is used - just numpy.

VectorStore holds:
  - self.vectors: (N, D) numpy array of chunk embeddings
  - self.chunks:  list of Chunk objects (text + source + heading)

It can be saved to / loaded from disk (data/index/) so the index
survives a Streamlit rerun without re-embedding every time.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import List, Tuple

import numpy as np

from .chunking import Chunk
from .embeddings import embed_query, embed_texts, embedding_model_name


class VectorStore:
    def __init__(self):
        self.vectors: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.chunks: List[Chunk] = []
        self.model_name: str = embedding_model_name()

    # ---- building the index -------------------------------------------------

    def add_chunks(self, chunks: List[Chunk]) -> None:
        if not chunks:
            return
        new_vectors = embed_texts([c.text for c in chunks])
        if self.vectors.size == 0:
            self.vectors = new_vectors
        else:
            self.vectors = np.vstack([self.vectors, new_vectors])
        self.chunks.extend(chunks)

    def source_names(self) -> List[str]:
        """Names of the documents in the index, in the order they were added."""
        return list(dict.fromkeys(c.source for c in self.chunks))

    def is_empty(self) -> bool:
        return len(self.chunks) == 0

    # ---- searching ------------------------------------------------------------

    def search(self, query: str, top_k: int = 4) -> List[Tuple[Chunk, float]]:
        """
        Embed the query and return the top_k (chunk, similarity_score)
        pairs, most relevant first, using cosine similarity.
        """
        if self.is_empty():
            return []

        query_vec = embed_query(query)
        scores = _cosine_similarity(query_vec, self.vectors)
        top_indices = np.argsort(-scores)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in top_indices]

    # ---- persistence ------------------------------------------------------------

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        np.save(os.path.join(directory, "vectors.npy"), self.vectors)
        metadata = {
            "model_name": self.model_name,
            "chunks": [asdict(c) for c in self.chunks],
        }
        with open(os.path.join(directory, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, directory: str) -> "VectorStore":
        store = cls()
        vectors_path = os.path.join(directory, "vectors.npy")
        chunks_path = os.path.join(directory, "chunks.json")
        if not (os.path.exists(vectors_path) and os.path.exists(chunks_path)):
            return store

        store.vectors = np.load(vectors_path)
        with open(chunks_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        store.model_name = metadata.get("model_name", store.model_name)
        store.chunks = [Chunk(**c) for c in metadata.get("chunks", [])]
        return store


def _cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    matrix_norms = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
    return matrix_norms @ query_norm
