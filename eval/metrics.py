"""Retrieval metrics over character spans, refusal metrics, and bootstrap CIs.

Relevance (default tau = 0.5): a passage is relevant to a gold span when
their overlap covers at least tau of the SHORTER of the two. Using the
shorter length lets a 400-character child count as relevant to a long gold
clause, and a long parent count when it contains a short gold clause. This
is a decision the draft section left open ("at least 50% of that span");
change ``tau`` or ``mode`` if the authors prefer the stricter reading
(``mode="span"``: overlap >= tau * span length).

* Hit@k     1 if any of the top k passages is relevant to any gold span
* Recall@k  share of gold spans covered at least tau by the union of the top k
* MRR@10    1 / rank of the first relevant passage (0 if none in top 10)
* nDCG@10   gain 2 = relevant; 1 = same document within ``neighbour_chars``
            of a gold span (partial credit for adjacent clauses); 0 otherwise.
            Ideal DCG assumes one gain-2 passage per gold span.

Passages without offsets (the v1 payload) are located in the document by
text search before scoring.
"""

from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

Span = Tuple[str, int, int]  # doc_id, start, end


def overlap(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def is_relevant(p: Span, g: Span, tau: float = 0.5, mode: str = "shorter") -> bool:
    if p[0] != g[0]:
        return False
    ov = overlap(p[1], p[2], g[1], g[2])
    if ov == 0:
        return False
    if mode == "span":
        return ov >= tau * (g[2] - g[1])
    return ov >= tau * min(p[2] - p[1], g[2] - g[1])


def covered(g: Span, passages: Sequence[Span]) -> float:
    """Share of gold span g covered by the union of passages."""
    ivs = sorted((max(p[1], g[1]), min(p[2], g[2])) for p in passages if p[0] == g[0])
    total, cur_s, cur_e = 0, None, None
    for s, e in ivs:
        if e <= s:
            continue
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total / max(1, g[2] - g[1])


def gain(p: Span, gold: Sequence[Span], tau: float, mode: str, neighbour_chars: int) -> int:
    if any(is_relevant(p, g, tau, mode) for g in gold):
        return 2
    for g in gold:
        if p[0] == g[0] and (abs(p[1] - g[2]) <= neighbour_chars or abs(g[1] - p[2]) <= neighbour_chars
                             or overlap(p[1], p[2], g[1], g[2]) > 0):
            return 1
    return 0


def retrieval_metrics(passages: Sequence[Span], gold: Sequence[Span], ks=(1, 3, 5),
                      tau: float = 0.5, mode: str = "shorter",
                      neighbour_chars: int = 2000) -> Dict[str, float]:
    rel = [any(is_relevant(p, g, tau, mode) for g in gold) for p in passages]
    out: Dict[str, float] = {}
    for k in ks:
        out[f"hit@{k}"] = float(any(rel[:k]))
        out[f"recall@{k}"] = (sum(covered(g, passages[:k]) >= tau for g in gold) / len(gold)) if gold else 0.0
    first = next((i for i, r in enumerate(rel[:10]) if r), None)
    out["mrr@10"] = 1.0 / (first + 1) if first is not None else 0.0
    gains = [gain(p, gold, tau, mode, neighbour_chars) for p in passages[:10]]
    dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = [2] * min(10, len(gold))
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    out["ndcg@10"] = dcg / idcg if idcg else 0.0
    out["n_passages"] = float(len(passages))
    return out


def locate_passage(text: str, doc_text: str) -> Optional[Tuple[int, int]]:
    i = doc_text.find(text)
    if i < 0:
        i = doc_text.find(text.strip())
        if i < 0:
            return None
        return i, i + len(text.strip())
    return i, i + len(text)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------
REFUSAL_MARKERS = ("i cannot find this in the current database",)


def is_refusal(record: Dict[str, object]) -> bool:
    prov = record.get("provenance")
    if isinstance(prov, dict):
        return prov.get("status") != "answer"
    ans = str(record.get("answer") or "").strip().lower()
    return any(ans.startswith(m) or ans == m for m in REFUSAL_MARKERS)


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
def bootstrap_ci(values: Sequence[float], n: int = 1000, alpha: float = 0.05,
                 seed: int = 13) -> Tuple[float, float, float]:
    if not values:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    m = len(values)
    means = sorted(sum(values[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    lo = means[int((alpha / 2) * n)]
    hi = means[min(n - 1, int((1 - alpha / 2) * n))]
    return sum(values) / m, lo, hi


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 1000,
                     seed: int = 13) -> Dict[str, float]:
    """Mean difference a - b over paired queries, its 95% CI, and the share of
    resamples where a <= b (one-sided p-value for 'a better than b')."""
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must be non-empty and equal length")
    rng = random.Random(seed)
    m = len(a)
    diffs = [x - y for x, y in zip(a, b)]
    boots = sorted(sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return {"mean_diff": sum(diffs) / m, "ci_low": boots[int(0.025 * n)],
            "ci_high": boots[min(n - 1, int(0.975 * n))],
            "p_a_not_better": sum(d <= 0 for d in boots) / n}


def mcnemar(a: Sequence[int], b: Sequence[int]) -> Dict[str, float]:
    """Exact McNemar test on paired binary outcomes (e.g. hit@1)."""
    b01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    b10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n = b01 + b10
    if n == 0:
        return {"b01": 0, "b10": 0, "p_value": 1.0}
    k = min(b01, b10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"b01": b01, "b10": b10, "p_value": min(1.0, 2 * p)}


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def aggregate(per_query: List[Dict[str, float]], keys: Sequence[str],
              fn: Callable[[Sequence[float]], Tuple[float, float, float]] = bootstrap_ci) -> Dict[str, Dict[str, float]]:
    out = {}
    for k in keys:
        vals = [r[k] for r in per_query if k in r]
        if not vals:
            continue
        mean, lo, hi = fn(vals)
        out[k] = {"mean": mean, "ci_low": lo, "ci_high": hi, "n": len(vals)}
    return out
