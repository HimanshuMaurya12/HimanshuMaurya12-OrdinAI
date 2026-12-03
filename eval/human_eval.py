"""Human evaluation: blinded annotation sheets and agreement statistics.

Export (one sheet per annotator, same items, shuffled with a fixed seed):

    python -m eval.human_eval export --runs runs/S1-v2__test__* runs/B1__test__* runs/B0__test__* \
        --queries eval/queries/<set>.jsonl --per-category 10 --annotators A B --out human_eval/round1

Writes ``sheet_A.csv``, ``sheet_B.csv`` (no system names) and ``key.csv``
(item -> system, query). Annotators fill:

* ``correctness``      0 wrong, 1 partly right, 2 right and complete
* ``response_type``    answer | refusal | hedged
* ``citation_support`` one label per cited sentence, in order: S supported,
                       U unsupported, C contradicted (e.g. "S,S,U")
* ``notes``            free text

Agreement:

    python -m eval.human_eval agree human_eval/round1/sheet_A.csv human_eval/round1/sheet_B.csv

prints Cohen's kappa (response_type), quadratic-weighted kappa
(correctness) and raw agreement. ``--ragas`` adds the Spearman correlation
between mean human correctness and RAGAS faithfulness per item.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

from .gold import load_queries

SHEET_FIELDS = ["item_id", "query", "passages", "response", "correctness", "response_type",
                "citation_support", "notes"]


def _passages_text(record) -> str:
    return "\n\n".join(f"[{p['label']}] {p['source_file']}"
                       + (f" ({p['section']})" if p.get("section") else "")
                       + f"\n{p['text']}" for p in record["passages"])


def export(args) -> None:
    rng = random.Random(args.seed)
    queries = {q.query_id: q for q in load_queries(args.queries)}
    runs = []
    for pattern in args.runs:
        runs.extend(sorted(glob.glob(pattern)))
    by_run = {}
    for run in runs:
        cfg = json.load(open(Path(run) / "config.json", encoding="utf-8"))
        recs = {json.loads(l)["query_id"]: json.loads(l) for l in open(Path(run) / "records.jsonl", encoding="utf-8")}
        by_run[cfg["system"]["name"]] = recs

    shared = set.intersection(*(set(r) for r in by_run.values())) if by_run else set()
    # all unanswerable + up to N answerable per category
    chosen = [q for q in shared if not queries[q].answerable]
    by_cat = defaultdict(list)
    for q in sorted(shared):
        if queries[q].answerable:
            by_cat[queries[q].category].append(q)
    for cat, ids in sorted(by_cat.items()):
        rng.shuffle(ids)
        chosen.extend(ids[: args.per_category])

    items = []
    for q in sorted(chosen):
        for system, recs in sorted(by_run.items()):
            items.append((system, q, recs[q]))
    rng.shuffle(items)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "system", "query_id", "category", "answerable"])
        for i, (system, q, _) in enumerate(items, 1):
            w.writerow([f"i{i:04d}", system, q, queries[q].category, queries[q].answerable])
    for ann in args.annotators:
        with open(out / f"sheet_{ann}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
            w.writeheader()
            for i, (_, q, rec) in enumerate(items, 1):
                w.writerow({"item_id": f"i{i:04d}", "query": rec["query"],
                            "passages": _passages_text(rec), "response": rec.get("answer") or "",
                            "correctness": "", "response_type": "", "citation_support": "", "notes": ""})
    print(f"{len(items)} items ({len(chosen)} queries x {len(by_run)} systems) -> {out}")


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def weighted_kappa(a: Sequence[int], b: Sequence[int], levels: Sequence[int] = (0, 1, 2)) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    k = len(levels)
    idx = {v: i for i, v in enumerate(levels)}
    w = [[((i - j) ** 2) / ((k - 1) ** 2) for j in range(k)] for i in range(k)]
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1
    ra = [sum(row) for row in obs]
    rb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = sum(w[i][j] * obs[i][j] for i in range(k) for j in range(k))
    den = sum(w[i][j] * ra[i] * rb[j] / n for i in range(k) for j in range(k))
    return 1 - num / den if den else 1.0


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx) ** 0.5
    vy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (vx * vy) if vx and vy else float("nan")


def _read(path) -> Dict[str, Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["item_id"]: r for r in csv.DictReader(f)}


def agree(args) -> None:
    a, b = _read(args.sheet_a), _read(args.sheet_b)
    ids = [i for i in a if i in b and a[i]["correctness"].strip() and b[i]["correctness"].strip()]
    ca = [int(a[i]["correctness"]) for i in ids]
    cb = [int(b[i]["correctness"]) for i in ids]
    ta = [a[i]["response_type"].strip().lower() for i in ids]
    tb = [b[i]["response_type"].strip().lower() for i in ids]
    print(f"items labelled by both: {len(ids)}")
    print(f"correctness: raw agreement {sum(x == y for x, y in zip(ca, cb)) / max(1, len(ids)):.3f}, "
          f"quadratic-weighted kappa {weighted_kappa(ca, cb):.3f}")
    print(f"response_type: raw agreement {sum(x == y for x, y in zip(ta, tb)) / max(1, len(ids)):.3f}, "
          f"Cohen's kappa {cohen_kappa(ta, tb):.3f}")
    if args.ragas and args.key:
        key = {r["item_id"]: r for r in csv.DictReader(open(args.key, newline="", encoding="utf-8"))}
        faith = {}
        for path in args.ragas:
            run = Path(path)
            system = json.load(open(run / "config.json", encoding="utf-8"))["system"]["name"]
            for l in open(run / "ragas.jsonl", encoding="utf-8"):
                r = json.loads(l)
                if "faithfulness" in r:
                    faith[(system, r["query_id"])] = r["faithfulness"]
        xs, ys = [], []
        for i, x, y in zip(ids, ca, cb):
            k = (key[i]["system"], key[i]["query_id"])
            if k in faith:
                xs.append((x + y) / 2)
                ys.append(faith[k])
        print(f"Spearman(human correctness, RAGAS faithfulness) over {len(xs)} items: {spearman(xs, ys):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--runs", nargs="+", required=True)
    e.add_argument("--queries", required=True)
    e.add_argument("--per-category", type=int, default=10)
    e.add_argument("--annotators", nargs="+", default=["A", "B"])
    e.add_argument("--seed", type=int, default=13)
    e.add_argument("--out", required=True)
    g = sub.add_parser("agree")
    g.add_argument("sheet_a")
    g.add_argument("sheet_b")
    g.add_argument("--key")
    g.add_argument("--ragas", nargs="*", help="Run dirs with ragas.jsonl")
    args = ap.parse_args()
    export(args) if args.cmd == "export" else agree(args)


if __name__ == "__main__":
    main()
