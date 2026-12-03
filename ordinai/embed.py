"""Embedding back ends.

``SentenceTransformerEmbedder`` is what v1 uses (bge-large-en-v1.5).
``HashEmbedder`` is a deterministic bag-of-words hashing embedder with no
model download; it exists only so tests and CI can run the whole pipeline
offline. Never report numbers produced with it.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import List, Sequence

from .config import EmbeddingConfig

TOKEN = re.compile(r"[a-z0-9]+")


class Embedder:
    name: str = "base"
    dim: int = 0

    def encode_documents(self, texts: Sequence[str]) -> List[List[float]]:
        raise NotImplementedError

    def encode_query(self, text: str) -> List[float]:
        raise NotImplementedError


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, cfg: EmbeddingConfig):
        from sentence_transformers import SentenceTransformer

        self.cfg = cfg
        self.name = cfg.model
        self.model = SentenceTransformer(cfg.model, device=cfg.device)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode_documents(self, texts: Sequence[str]) -> List[List[float]]:
        vecs = self.model.encode(list(texts), batch_size=self.cfg.batch_size,
                                 normalize_embeddings=self.cfg.normalize,
                                 show_progress_bar=len(texts) > 256)
        return [v.tolist() for v in vecs]

    def encode_query(self, text: str) -> List[float]:
        q = f"{self.cfg.query_instruction}{text}" if self.cfg.query_instruction else text
        return self.model.encode(q, normalize_embeddings=self.cfg.normalize).tolist()


class HashEmbedder(Embedder):
    """Feature-hashed term frequencies, L2-normalised. Test use only."""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _vec(self, text: str) -> List[float]:
        v = [0.0] * self.dim
        for tok in TOKEN.findall(text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def encode_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]

    def encode_query(self, text: str) -> List[float]:
        return self._vec(text)


def make_embedder(cfg: EmbeddingConfig) -> Embedder:
    if cfg.model.startswith("hash"):
        dim = int(cfg.model.split("-")[1]) if "-" in cfg.model else 256
        return HashEmbedder(dim)
    return SentenceTransformerEmbedder(cfg)
