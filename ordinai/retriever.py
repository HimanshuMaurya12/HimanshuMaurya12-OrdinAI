"""Retrieval: dense, BM25, hybrid (RRF), optional cross-encoder reranking,
parent expansion and the v1 dedupe-by-file rule, each behind a flag.

Selection rule, chosen to keep v1 exact and make ablation A2 meaningful:

* ``dedupe_by_file=True`` (v1): take the top ``top_k`` retrieval units, map
  each to its parent, keep the first parent per source file. Result has at
  most ``top_k`` passages and often fewer.
* ``dedupe_by_file=False`` (A2 "off"): walk the ranking and keep units until
  ``top_k`` distinct passages are collected (distinct parents when
  ``parent_expansion`` is on, distinct children otherwise).

For pure dense retrieval with ``dedupe_by_file=True`` the vector store is
asked for exactly ``top_k`` hits, as v1 does; every other mode asks for
``candidate_k`` candidates first.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

from .bm25 import BM25Index, rrf_fuse
from .config import PipelineConfig
from .corpus import make_doc_id
from .embed import Embedder, make_embedder
from .store import ChunkStore, VectorStore, make_vector_store


@dataclass
class Passage:
    rank: int
    label: str                 # "P1", "P2", ... as shown to the generator
    passage_id: str            # parent id (expanded) or unit id
    unit_id: str               # the retrieval unit (child) that was hit
    doc_id: str
    source_file: str
    text: str
    start: Optional[int]       # offsets of ``text`` in the document; None for v1 payloads
    end: Optional[int]
    section: Optional[str]
    score: float
    scores: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class Candidate:
    unit_id: str
    score: float
    payload: Dict[str, object]
    scores: Dict[str, float] = field(default_factory=dict)


class Retriever:
    def __init__(self, cfg: PipelineConfig, embedder: Optional[Embedder] = None,
                 vector_store: Optional[VectorStore] = None,
                 chunk_store: Optional[ChunkStore] = None,
                 bm25: Optional[BM25Index] = None, reranker=None):
        self.cfg = cfg
        r = cfg.retrieval
        local = cfg.index.local_dir
        self.chunks = chunk_store
        if self.chunks is None and os.path.exists(os.path.join(local, "chunks.jsonl.gz")):
            self.chunks = ChunkStore.load(os.path.join(local, "chunks.jsonl.gz"))
        self.embedder = embedder
        self.vs = vector_store
        if r.mode in ("dense", "hybrid"):
            self.embedder = self.embedder or make_embedder(cfg.embedding)
            self.vs = self.vs or make_vector_store(cfg.index)
        self.bm25 = bm25
        if r.mode in ("bm25", "hybrid") and self.bm25 is None:
            path = os.path.join(local, "bm25.json.gz")
            if not os.path.exists(path):
                raise FileNotFoundError(f"{path} missing; build a v2 index first (python -m ordinai.index)")
            self.bm25 = BM25Index.load(path)
        self.reranker = reranker
        if r.reranker and self.reranker is None:
            from .rerank import CrossEncoderReranker
            self.reranker = CrossEncoderReranker(r.reranker, device=r.reranker_device)

    # -- candidate generation ---------------------------------------------
    def _payload_from_store(self, unit_id: str) -> Dict[str, object]:
        c = self.chunks.get(unit_id) if self.chunks else None
        if c is None:
            return {"chunk_id": unit_id}
        parent = self.chunks.get(c.parent_id) if c.parent_id else None
        return {
            "chunk_id": c.chunk_id, "source_file": c.source_file, "doc_id": c.doc_id,
            "child_text": c.text, "parent_text": parent.text if parent else c.text,
            "parent_id": c.parent_id or c.chunk_id, "start": c.start, "end": c.end,
            "parent_start": parent.start if parent else c.start,
            "parent_end": parent.end if parent else c.end, "section": c.section,
        }

    def candidates(self, query: str, timings: Optional[Dict[str, float]] = None) -> List[Candidate]:
        import time
        r = self.cfg.retrieval
        timings = timings if timings is not None else {}
        simple_v1 = (r.mode == "dense" and r.dedupe_by_file and not r.reranker)
        n = r.top_k if simple_v1 else max(r.candidate_k, r.top_k)

        dense: List[Tuple[str, float, Dict[str, object]]] = []
        sparse: List[Tuple[str, float]] = []
        if r.mode in ("dense", "hybrid"):
            t = time.perf_counter()
            qv = self.embedder.encode_query(query)
            timings["embed_ms"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            dense = self.vs.search(qv, n)
            timings["dense_ms"] = (time.perf_counter() - t) * 1000
        if r.mode in ("bm25", "hybrid"):
            t = time.perf_counter()
            sparse = self.bm25.search(query, n)
            timings["bm25_ms"] = (time.perf_counter() - t) * 1000

        if r.mode == "dense":
            return [Candidate(cid, s, p, {"dense": s}) for cid, s, p in dense]
        if r.mode == "bm25":
            return [Candidate(cid, s, self._payload_from_store(cid), {"bm25": s}) for cid, s in sparse]
        # hybrid
        dense_by_id = {cid: (s, p) for cid, s, p in dense}
        sparse_by_id = dict(sparse)
        fused = rrf_fuse([[c for c, _, _ in dense], [c for c, _ in sparse]], k=r.rrf_k)
        out = []
        for cid, s in fused:
            payload = dense_by_id[cid][1] if cid in dense_by_id else self._payload_from_store(cid)
            sc = {"rrf": s}
            if cid in dense_by_id:
                sc["dense"] = dense_by_id[cid][0]
            if cid in sparse_by_id:
                sc["bm25"] = sparse_by_id[cid]
            out.append(Candidate(cid, s, payload, sc))
        return out

    # -- selection ----------------------------------------------------------
    def retrieve(self, query: str, timings: Optional[Dict[str, float]] = None) -> List[Passage]:
        import time
        r = self.cfg.retrieval
        if r.mode == "none":
            return []
        timings = timings if timings is not None else {}
        cands = self.candidates(query, timings)
        if self.reranker is not None and cands:
            t = time.perf_counter()
            head = cands[: r.rerank_candidates]
            scores = self.reranker.score(query, [str(c.payload.get("child_text", "")) for c in head])
            for c, s in zip(head, scores):
                c.scores["rerank"] = float(s)
                c.score = float(s)
            head.sort(key=lambda c: -c.score)
            cands = head
            timings["rerank_ms"] = (time.perf_counter() - t) * 1000

        passages: List[Passage] = []
        if r.dedupe_by_file:
            seen_files = set()
            for c in cands[: r.top_k]:
                src = str(c.payload.get("source_file", "Unknown Source"))
                if src in seen_files:
                    continue
                seen_files.add(src)
                passages.append(self._make_passage(c, len(passages) + 1))
        else:
            seen = set()
            for c in cands:
                p = self._make_passage(c, len(passages) + 1)
                key = p.passage_id if r.dedupe_parents else (p.passage_id, c.unit_id)
                if key in seen:
                    continue
                seen.add(key)
                passages.append(p)
                if len(passages) >= r.top_k:
                    break
        return passages

    def _make_passage(self, c: Candidate, rank: int) -> Passage:
        pl = c.payload
        src = str(pl.get("source_file", "Unknown Source"))
        doc_id = str(pl.get("doc_id") or make_doc_id(src))
        expand = self.cfg.retrieval.parent_expansion
        if expand:
            text = str(pl.get("parent_text", ""))
            pid = str(pl.get("parent_id") or self._legacy_parent_id(c.unit_id))
            start, end = pl.get("parent_start"), pl.get("parent_end")
        else:
            text = str(pl.get("child_text", ""))
            pid = c.unit_id
            start, end = pl.get("start"), pl.get("end")
        return Passage(rank=rank, label=f"P{rank}", passage_id=pid, unit_id=c.unit_id,
                       doc_id=doc_id, source_file=src, text=text,
                       start=int(start) if start is not None else None,
                       end=int(end) if end is not None else None,
                       section=pl.get("section"), score=c.score, scores=dict(c.scores))

    @staticmethod
    def _legacy_parent_id(unit_id: str) -> str:
        # v1 ids look like "<file>_p<n>_c<m>"
        return unit_id.rsplit("_c", 1)[0] if "_c" in unit_id else unit_id
