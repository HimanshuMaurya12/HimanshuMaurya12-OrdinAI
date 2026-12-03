"""Pick k for B1-matched: the smallest k whose mean context length on the
dev split is at least S1-v2's (context-budget control in the draft's 5.1).

    python scripts/match_context.py --reference runs/S1-v2__dev__... \
        --queries eval/queries/<set>.jsonl --corpus /path/to/OrdinAI_Cleaned_JSONs

Runs B1 retrieval-only for k = 1..--max-k on the dev split (no generation,
no API cost) and prints the k to put in configs/systems.json under B1-matched.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.gold import load_queries  # noqa: E402
from ordinai.config import system_config  # noqa: E402
from ordinai.retriever import Retriever  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, help="Run dir of S1-v2 on the dev split")
    ap.add_argument("--queries", required=True)
    ap.add_argument("--system", default="B1")
    ap.add_argument("--max-k", type=int, default=15)
    args = ap.parse_args()

    ref = [json.loads(l) for l in open(Path(args.reference) / "records.jsonl", encoding="utf-8")]
    target = sum(r["context_chars"] for r in ref) / len(ref)
    dev = [q for q in load_queries(args.queries) if q.split == "dev"]
    cfg = system_config(args.system, {"retrieval": {"top_k": args.max_k}, "generation": {"backend": "none"}})
    retr = Retriever(cfg)
    lens = {k: 0 for k in range(1, args.max_k + 1)}
    for q in dev:
        ps = retr.retrieve(q.query)
        for k in lens:
            lens[k] += sum(len(p.text) for p in ps[:k])
    print(f"S1-v2 mean context: {target:.0f} chars")
    best = None
    for k in sorted(lens):
        mean = lens[k] / len(dev)
        print(f"k={k:2d} mean context {mean:.0f} chars")
        if best is None and mean >= target:
            best = k
    print(f"-> B1-matched top_k = {best or args.max_k}")


if __name__ == "__main__":
    main()
