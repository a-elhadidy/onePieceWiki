"""Semantic search with OpenAI embeddings.

Every chunk is embedded once and cached in storage/embeddings_<model>.npz. The cache is
reused as long as the model and the chunk texts are unchanged, so restarting the backend
costs nothing. Each question costs one small embedding call.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np

from .loader import Chunk
from .models import EmbeddingModel

log = logging.getLogger(__name__)


def chunk_text_for_embedding(chunk: Chunk) -> str:
    # The section title gives the embedding its subject ("Sanji: His bounty is ...").
    return f"{chunk.section}\n{chunk.text}"


class EmbeddingIndex:
    def __init__(self, client, model: EmbeddingModel, chunks: list[Chunk],
                 cache_dir: Path | None = None, batch_size: int = 96):
        self.client = client
        self.model = model
        self.batch_size = batch_size
        texts = [chunk_text_for_embedding(c) for c in chunks]
        fingerprint = hashlib.sha256("\x1e".join(texts).encode("utf-8")).hexdigest()
        cache = cache_dir / f"embeddings_{model.value}.npz" if cache_dir else None

        vecs = self._load(cache, fingerprint, len(texts))
        if vecs is None:
            log.info("Embedding %d chunks with %s ...", len(texts), model.value)
            vecs = self._embed(texts)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache, vectors=vecs, fingerprint=fingerprint)
        self.vectors = vecs
        self._query_cache: dict[str, np.ndarray] = {}

    @staticmethod
    def _load(cache: Path | None, fingerprint: str, n: int) -> np.ndarray | None:
        if not cache or not cache.exists():
            return None
        data = np.load(cache)
        if str(data["fingerprint"]) != fingerprint or data["vectors"].shape[0] != n:
            log.info("Embedding cache is stale; re-embedding")
            return None
        return data["vectors"]

    def _embed(self, texts: list[str]) -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = self.client.embeddings.create(model=self.model.value,
                                                 input=texts[i:i + self.batch_size])
            out.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        vecs = np.asarray(out, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.where(norms == 0, 1, norms)

    def query_vector(self, query: str) -> np.ndarray:
        if query not in self._query_cache:
            if len(self._query_cache) > 512:
                self._query_cache.clear()
            self._query_cache[query] = self._embed([query])[0]
        return self._query_cache[query]

    def scores(self, query: str) -> np.ndarray:
        """Cosine similarity between the question and every chunk."""
        return self.vectors @ self.query_vector(query)
