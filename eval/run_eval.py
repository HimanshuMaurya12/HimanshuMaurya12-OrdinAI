"""Run one system over a query set and score it (build plan step 4).

    python -m eval.run_eval --system S1-v2 --queries eval/queries/draft_v0.jsonl \
        --corpus /path/to/OrdinAI_Cleaned_JSONs --split test

Writes ``runs/<system>__<split>__<UTC time>/``:

* ``records.jsonl``  one pipeline record per query (passages, offsets, raw
                     output, provenance, timings, usage, model id)
* ``per_query.jsonl`` retrieval and refusal scores per query
* ``metrics.json``   means with 95% bootstrap CIs, latency p50/p95, tokens
* ``config.json``    the resolved system config and the run's arguments

Retrieval metrics are computed on the passages actually sent to the
generator. Add ``--set generation.backend=none`` for a retrieval-only run
(no API calls, no cost).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from ordinai.config import deep_merge, parse_override, system_config
from ordinai.corpus import load_corpus
from ordinai.pipeline import OrdinAIPipeline

from .gold import load_queries, resolve_spans
from .metrics import (aggregate, bootstrap_ci, is_refusal, locate_passage, percentile,
                      retrieval_metrics)

RETRIEVAL_KEYS = ["hit@1", "hit@3", "hit@5", "recall@1", "recall@3", "recall@5", "mrr@10", "ndcg@10"]


def passage_spans(record: Dict[str, object], docs) -> List[tuple]:
    spans = []
    for p in record["passages"]:  # type: ignore[index]
        s, e = p.get("start"), p.get("end")
        if s is None or e is None:
            d = docs.get(p["doc_id"])
            loc = locate_passage(p["text"], d.text) if d else None
            if loc is None:
                spans.append((p["doc_id"], -1, -1))  # unlocatable: counts as irrelevant
                continue
            s, e = loc
        spans.append((p["doc_id"], int(s), int(e)))
    return spans


def score_record(record, q, docs, tau: float, mode: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if q.answerable and record["passages"] is not None:
        gold = [(g.doc_id, g.start, g.end) for g in q.spans]
        if gold:
            out.update(retrieval_metrics(passage_spans(record, docs), gold, tau=tau, mode=mode))
    if record.get("raw_output") is not None and not record.get("error"):
        ref = is_refusal(record)
        if q.answerable:
            out["false_refusal"] = float(ref)
        else:
            out["refusal_accuracy"] = float(ref)
    out["context_tokens_approx"] = float(record["context_tokens_approx"])
    for k, v in (record.get("timings_ms") or {}).items():
        out[f"latency_{k}"] = float(v)
    for k, v in (record.get("usage") or {}).items():
        out[f"usage_{k}"] = float(v)
    return out


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--corpus", required=True, help="Cleaned-JSON folder used to resolve gold quotes")
    ap.add_argument("--split", default="all", help="dev | test | all")
    ap.add_argument("--set", action="append", default=[], help="Config override, e.g. retrieval.top_k=10")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--relevance-mode", default="shorter", choices=["shorter", "span"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--allow-draft", action="store_true",
                    help="Allow queries whose provenance.status is draft-unreviewed (smoke tests only)")
    args = ap.parse_args(argv)

    extra: Dict[str, object] = {}
    for s in args.set:
        extra = deep_merge(extra, parse_override(s))
    cfg = system_config(args.system, extra)

    queries = load_queries(args.queries)
    if args.split != "all":
        queries = [q for q in queries if q.split == args.split]
    drafts = [q.query_id for q in queries if q.provenance.get("status") == "draft-unreviewed"]
    if drafts and not args.allow_draft:
        sys.exit(f"{len(drafts)} queries are draft-unreviewed. Review them first, or pass "
                 "--allow-draft for a smoke test whose numbers must not be reported.")
    if args.limit:
        queries = queries[: args.limit]

    docs = load_corpus(args.corpus)
    problems = resolve_spans(queries, docs)
    if problems:
        sys.exit("Gold evidence problems:\n  " + "\n  ".join(problems))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out) / f"{cfg.name}__{args.split}__{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({"system": cfg.to_dict(), "args": vars(args), "n_queries": len(queries),
                   "draft_queries": len(drafts)}, f, indent=2)

    pipe = OrdinAIPipeline(cfg)
    per_query = []
    with open(out_dir / "records.jsonl", "w", encoding="utf-8") as rec_f, \
            open(out_dir / "per_query.jsonl", "w", encoding="utf-8") as pq_f:
        for i, q in enumerate(queries, 1):
            record = pipe.run(q.query, q.query_id)
            record["category"] = q.category
            record["answerable"] = q.answerable
            rec_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            scores = score_record(record, q, docs, args.tau, args.relevance_mode)
            scores.update({"query_id": q.query_id, "category": q.category})
            pq_f.write(json.dumps(scores) + "\n")
            per_query.append(scores)
            print(f"[{i}/{len(queries)}] {q.query_id} " +
                  " ".join(f"{k}={scores[k]:.2f}" for k in ("hit@1", "recall@5") if k in scores))

    summary = summarise(per_query)
    summary["system"] = cfg.name
    summary["n_queries"] = len(queries)
    summary["draft_queries"] = len(drafts)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary["overall"], indent=2))
    print(f"-> {out_dir}")


def summarise(per_query: List[Dict[str, float]]) -> Dict[str, object]:
    keys = RETRIEVAL_KEYS + ["false_refusal", "refusal_accuracy", "context_tokens_approx"]
    overall = aggregate(per_query, keys)
    by_cat = {}
    for cat in sorted({r["category"] for r in per_query}):
        rows = [r for r in per_query if r["category"] == cat]
        by_cat[cat] = aggregate(rows, keys)
    lat = {}
    for k in sorted({k for r in per_query for k in r if k.startswith("latency_")}):
        vals = [r[k] for r in per_query if k in r]
        lat[k] = {"p50": percentile(vals, 0.5), "p95": percentile(vals, 0.95)}
    usage = {}
    for k in sorted({k for r in per_query for k in r if k.startswith("usage_")}):
        vals = [r[k] for r in per_query if k in r]
        usage[k] = {"total": sum(vals), "mean": sum(vals) / len(vals)}
    return {"overall": overall, "by_category": by_cat, "latency_ms": lat, "usage": usage}


if __name__ == "__main__":
    main()
