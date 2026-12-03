"""Cross-encoder reranker (build plan step 9).

Default model when enabled: ``BAAI/bge-reranker-base`` (open weights, MIT,
runs on CPU at about a second per 50 pairs; use a GPU for interactive
latency). ``BAAI/bge-reranker-v2-m3`` is the stronger, larger option.
"""

from __future__ import annotations

from typing import List, Sequence


class CrossEncoderReranker:
    def __init__(self, model: str, device: str = "cpu", batch_size: int = 16, max_length: int = 512):
        from sentence_transformers import CrossEncoder

        self.name = model
        self.batch_size = batch_size
        self.model = CrossEncoder(model, device=device, max_length=max_length)

    def score(self, query: str, texts: Sequence[str]) -> List[float]:
        if not texts:
            return []
        pairs = [(query, t) for t in texts]
        return [float(s) for s in self.model.predict(pairs, batch_size=self.batch_size)]


class LexicalOverlapReranker:
    """Dependency-free stand-in used by tests: share of query terms in the text."""

    name = "lexical-overlap"

    def score(self, query: str, texts: Sequence[str]) -> List[float]:
        from .bm25 import tokenize

        q = set(tokenize(query))
        out = []
        for t in texts:
            toks = set(tokenize(t))
            out.append(len(q & toks) / (len(q) or 1))
        return out
