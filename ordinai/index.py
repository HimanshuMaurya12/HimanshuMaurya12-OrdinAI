"""Build an index from the cleaned-JSON corpus (build plan step 2).

Writes, under ``index.local_dir``:

* ``chunks.jsonl.gz``  every parent and child, with offsets
* ``bm25.json.gz``     BM25 over the retrieval units (children)
* ``manifest.csv``     the corpus manifest (step 1)
* ``index_meta.json``  the exact config, splitter, model and counts used
* ``vectors.jsonl.gz`` only for the in-memory backend

and child vectors into the configured vector store. It never writes to the
v1 collection ``ordinai_finance``.

Usage:
    python -m ordinai.index --corpus /path/to/OrdinAI_Cleaned_JSONs --system S1-v2
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from .bm25 import BM25Index
from .chunking import Chunk, chunk_document, splitter_name
from .config import PipelineConfig, parse_override, system_config, deep_merge
from .corpus import Document, load_corpus, write_manifest
from .embed import make_embedder
from .store import ChunkStore, make_vector_store


def build_index(cfg: PipelineConfig, corpus_dir: str, limit: Optional[int] = None,
                skip_vectors: bool = False, docs: Optional[Dict[str, Document]] = None) -> Dict[str, object]:
    t0 = time.time()
    out_dir = Path(cfg.index.local_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = docs if docs is not None else load_corpus(corpus_dir, limit)
    print(f"[index] {len(docs)} documents from {corpus_dir}")

    store = ChunkStore()
    parents_by_id: Dict[str, Chunk] = {}
    n_section_parsed = 0
    for d in docs.values():
        parents, children = chunk_document(d.doc_id, d.source_file, d.text, cfg.chunking)
        if cfg.chunking.strategy == "section" and parents and parents[0].meta.get("section_parsed"):
            n_section_parsed += 1
        store.add(parents)
        if children is not parents:
            store.add(children)
        for p in parents:
            parents_by_id[p.chunk_id] = p
    units = [c for c in store.chunks.values()
             if c.level == "child" or cfg.chunking.strategy == "flat"]
    print(f"[index] {len(parents_by_id)} parents, {len(units)} retrieval units")
    store.save(str(out_dir / "chunks.jsonl.gz"))
    BM25Index().build((c.chunk_id, c.text) for c in units).save(str(out_dir / "bm25.json.gz"))
    write_manifest(docs.values(), str(out_dir / "manifest.csv"))

    n_vectors = 0
    embed_name = None
    if not skip_vectors and cfg.retrieval.mode != "none":
        embedder = make_embedder(cfg.embedding)
        embed_name = embedder.name
        vs = make_vector_store(cfg.index, dim=embedder.dim, create=True)
        doc_meta = {d.doc_id: {"issuer": d.issuer, "issue_date": d.issue_date} for d in docs.values()}
        batch = 512
        for i in range(0, len(units), batch):
            part = units[i:i + batch]
            vecs = embedder.encode_documents([c.text for c in part])
            vs.upsert(part, vecs, parents_by_id, doc_meta)
            n_vectors += len(part)
            print(f"[index] embedded {n_vectors}/{len(units)}")
        if hasattr(vs, "save"):
            vs.save()
        vs.close()

    meta = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "corpus_dir": os.path.abspath(corpus_dir),
        "n_documents": len(docs),
        "n_parents": len(parents_by_id),
        "n_units": len(units),
        "n_vectors": n_vectors,
        "n_section_parsed_docs": n_section_parsed if cfg.chunking.strategy == "section" else None,
        "splitter": splitter_name(),
        "embedder": embed_name,
        "config": cfg.to_dict(),
        "seconds": round(time.time() - t0, 1),
    }
    with open(out_dir / "index_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[index] done in {meta['seconds']}s -> {out_dir}")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="Folder of cleaned JSONs")
    ap.add_argument("--system", default="S1-v2", help="Named system in configs/systems.json")
    ap.add_argument("--set", action="append", default=[], help="Override, e.g. index.local_dir=indexes/x")
    ap.add_argument("--limit", type=int, default=None, help="Index only the first N files (smoke tests)")
    ap.add_argument("--skip-vectors", action="store_true", help="Chunks + BM25 only")
    args = ap.parse_args()
    extra: Dict[str, object] = {}
    for s in args.set:
        extra = deep_merge(extra, parse_override(s))
    cfg = system_config(args.system, extra)
    build_index(cfg, args.corpus, args.limit, args.skip_vectors)


if __name__ == "__main__":
    main()
