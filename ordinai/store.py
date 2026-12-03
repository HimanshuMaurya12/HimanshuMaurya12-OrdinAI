"""Chunk store and vector stores.

The chunk store (``chunks.jsonl.gz``) keeps every parent and child with its
text and offsets, independent of the vector database, so BM25, parent
expansion, provenance and evaluation all read from one place.

Vector stores hold child embeddings only (as v1 does):

* ``QdrantStore`` writes the v1 payload keys (``source_file``,
  ``child_text``, ``parent_text``, ``chunk_id``) plus the new ones
  (``doc_id``, ``parent_id``, offsets, ``section``, ``issuer``,
  ``issue_date``), so the existing FastAPI backend and frontend keep working
  against a new collection. With ``legacy_payload=True`` it reads the v1
  collection ``ordinai_finance`` as it is.
* ``MemoryStore`` is exact cosine search in memory (numpy when available),
  for tests and small local runs.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .chunking import Chunk
from .config import IndexConfig

NAMESPACE = uuid.UUID("6f1c2a8e-3b7d-4e1f-9a2c-0d5e8b7f4a11")


class ChunkStore:
    def __init__(self) -> None:
        self.chunks: Dict[str, Chunk] = {}

    def add(self, chunks: Iterable[Chunk]) -> None:
        for c in chunks:
            self.chunks[c.chunk_id] = c

    def get(self, chunk_id: str) -> Optional[Chunk]:
        return self.chunks.get(chunk_id)

    def children(self) -> List[Chunk]:
        return [c for c in self.chunks.values() if c.level == "child"]

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for c in self.chunks.values():
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: str) -> "ChunkStore":
        cs = cls()
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                cs.chunks[d["chunk_id"]] = Chunk(**d)
        return cs


# ----------------------------------------------------------------------------
class VectorStore:
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]],
               parents: Dict[str, Chunk], doc_meta: Dict[str, Dict[str, object]]) -> None:
        raise NotImplementedError

    def search(self, vector: Sequence[float], k: int) -> List[Tuple[str, float, Dict[str, object]]]:
        raise NotImplementedError

    def count(self) -> int:
        raise NotImplementedError

    def close(self) -> None:
        pass


def payload_for(c: Chunk, parent: Optional[Chunk], meta: Dict[str, object]) -> Dict[str, object]:
    return {
        # v1 keys
        "source_file": c.source_file,
        "child_text": c.text,
        "parent_text": parent.text if parent else c.text,
        "chunk_id": c.chunk_id,
        # added in v2
        "doc_id": c.doc_id,
        "parent_id": c.parent_id or c.chunk_id,
        "start": c.start,
        "end": c.end,
        "parent_start": parent.start if parent else c.start,
        "parent_end": parent.end if parent else c.end,
        "section": c.section,
        "issuer": meta.get("issuer"),
        "issue_date": meta.get("issue_date"),
    }


class MemoryStore(VectorStore):
    def __init__(self, local_dir: Optional[str] = None):
        self.ids: List[str] = []
        self.payloads: List[Dict[str, object]] = []
        self.vectors: List[List[float]] = []
        self.local_dir = local_dir
        self._np = None
        try:
            import numpy as np  # noqa: F401
            self._np = np
        except ImportError:
            pass
        self._matrix = None
        if local_dir and os.path.exists(os.path.join(local_dir, "vectors.jsonl.gz")):
            self._load()

    def upsert(self, chunks, vectors, parents, doc_meta):
        for c, v in zip(chunks, vectors):
            p = parents.get(c.parent_id) if c.parent_id else None
            self.ids.append(c.chunk_id)
            self.payloads.append(payload_for(c, p, doc_meta.get(c.doc_id, {})))
            self.vectors.append(list(v))
        self._matrix = None

    def _norm(self, v: Sequence[float]) -> List[float]:
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def search(self, vector, k):
        if not self.vectors:
            return []
        if self._np is not None:
            np = self._np
            if self._matrix is None:
                m = np.asarray(self.vectors, dtype=np.float32)
                m /= np.linalg.norm(m, axis=1, keepdims=True).clip(min=1e-12)
                self._matrix = m
            q = np.asarray(vector, dtype=np.float32)
            q /= max(float(np.linalg.norm(q)), 1e-12)
            scores = self._matrix @ q
            k = min(k, len(scores))
            idx = np.argpartition(-scores, k - 1)[:k]
            idx = idx[np.argsort(-scores[idx], kind="stable")]
            return [(self.ids[i], float(scores[i]), self.payloads[i]) for i in idx]
        q = self._norm(vector)
        scored = []
        for i, v in enumerate(self.vectors):
            nv = self._norm(v)
            scored.append((sum(a * b for a, b in zip(q, nv)), i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [(self.ids[i], s, self.payloads[i]) for s, i in scored[:k]]

    def count(self):
        return len(self.ids)

    def save(self) -> None:
        if not self.local_dir:
            return
        Path(self.local_dir).mkdir(parents=True, exist_ok=True)
        with gzip.open(os.path.join(self.local_dir, "vectors.jsonl.gz"), "wt", encoding="utf-8") as f:
            for i, p, v in zip(self.ids, self.payloads, self.vectors):
                f.write(json.dumps({"id": i, "payload": p, "vector": v}) + "\n")

    def _load(self) -> None:
        with gzip.open(os.path.join(self.local_dir, "vectors.jsonl.gz"), "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                self.ids.append(d["id"])
                self.payloads.append(d["payload"])
                self.vectors.append(d["vector"])


class QdrantStore(VectorStore):
    def __init__(self, cfg: IndexConfig, dim: Optional[int] = None, create: bool = False):
        from qdrant_client import QdrantClient
        from qdrant_client.http import models

        self.models = models
        self.cfg = cfg
        if cfg.qdrant_path:
            self.client = QdrantClient(path=cfg.qdrant_path)
        else:
            self.client = QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
        self.collection = cfg.collection
        if create:
            if dim is None:
                raise ValueError("dim is required to create a collection")
            if cfg.collection == "ordinai_finance":
                raise ValueError("Refusing to write into the v1 collection 'ordinai_finance'; "
                                 "set index.collection to a new name.")
            if not self.client.collection_exists(self.collection):
                self.client.create_collection(
                    self.collection,
                    vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
                )

    def upsert(self, chunks, vectors, parents, doc_meta):
        points = []
        for c, v in zip(chunks, vectors):
            p = parents.get(c.parent_id) if c.parent_id else None
            pid = str(uuid.uuid5(NAMESPACE, c.chunk_id))  # deterministic: re-runs overwrite
            points.append(self.models.PointStruct(id=pid, vector=list(v),
                                                  payload=payload_for(c, p, doc_meta.get(c.doc_id, {}))))
        for i in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[i:i + 256])

    def search(self, vector, k):
        res = self.client.query_points(self.collection, query=list(vector), limit=k, with_payload=True)
        out = []
        for hit in res.points:
            payload = dict(hit.payload or {})
            cid = payload.get("chunk_id") or str(hit.id)
            out.append((cid, float(hit.score), payload))
        return out

    def count(self):
        return int(self.client.count(self.collection, exact=True).count)

    def scroll_payloads(self, keys: Sequence[str], batch: int = 1024):
        """Yield payload dicts (only ``keys``) for every point; used by the audit."""
        offset = None
        while True:
            points, offset = self.client.scroll(self.collection, limit=batch, offset=offset,
                                                with_payload=list(keys), with_vectors=False)
            for p in points:
                yield p.payload or {}
            if offset is None:
                break

    def close(self):
        self.client.close()


def make_vector_store(cfg: IndexConfig, dim: Optional[int] = None, create: bool = False) -> VectorStore:
    if cfg.backend == "memory":
        return MemoryStore(cfg.local_dir)
    return QdrantStore(cfg, dim=dim, create=create)
