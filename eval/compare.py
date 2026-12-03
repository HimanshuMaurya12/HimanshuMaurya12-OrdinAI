"""Paired comparison of two runs on the same queries.

    python -m eval.compare runs/S2__test__... runs/S1-v2__test__... --metric hit@1 recall@5

Reports the mean difference (first minus second) with a paired-bootstrap 95%
CI, and an exact McNemar test for binary metrics (hit@k, refusals).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import mcnemar, paired_bootstrap


def load(run_dir: str):
    rows = {}
    with open(Path(run_dir) / "per_query.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows[r["query_id"]] = r
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--metric", nargs="+", default=["hit@1", "recall@5", "mrr@10"])
    args = ap.parse_args()
    a, b = load(args.run_a), load(args.run_b)
    for m in args.metric:
        ids = sorted(q for q in a if q in b and m in a[q] and m in b[q])
        if not ids:
            print(f"{m}: no shared queries")
            continue
        xa, xb = [a[q][m] for q in ids], [b[q][m] for q in ids]
        res = paired_bootstrap(xa, xb)
        line = (f"{m}: n={len(ids)} diff={res['mean_diff']:+.3f} "
                f"[{res['ci_low']:+.3f}, {res['ci_high']:+.3f}]")
        if set(xa) <= {0.0, 1.0} and set(xb) <= {0.0, 1.0}:
            mc = mcnemar([int(x) for x in xa], [int(x) for x in xb])
            line += f" McNemar p={mc['p_value']:.3f} (a-only {mc['b10']}, b-only {mc['b01']})"
        print(line)


if __name__ == "__main__":
    main()
