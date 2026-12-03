"""Assign a stratified dev/test split (20/80 by default) to a query file.

    python scripts/split_queries.py eval/queries/<set>.jsonl --dev-share 0.2 --seed 13

Queries that already have a ``split`` keep it unless ``--reassign`` is
given, so adding queries later never moves an existing test query into dev.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--dev-share", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--reassign", action="store_true")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.path, encoding="utf-8") if l.strip()]
    rng = random.Random(args.seed)
    by_cat = defaultdict(list)
    for r in rows:
        if args.reassign or not r.get("split"):
            by_cat[r["category"]].append(r)
    for cat, items in sorted(by_cat.items()):
        items.sort(key=lambda r: r["query_id"])
        rng.shuffle(items)
        n_dev = round(len(items) * args.dev_share)
        for i, r in enumerate(items):
            r["split"] = "dev" if i < n_dev else "test"
    with open(args.path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = defaultdict(lambda: defaultdict(int))
    for r in rows:
        counts[r["category"]][r["split"]] += 1
    for cat, c in sorted(counts.items()):
        print(f"{cat:16s} dev={c['dev']:3d} test={c['test']:3d}")


if __name__ == "__main__":
    main()
