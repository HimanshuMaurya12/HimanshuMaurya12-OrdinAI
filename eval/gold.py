"""Query set loading and gold-span resolution.

Gold evidence is written as quotes, not offsets: ``{"doc_id", "quote"}``.
At evaluation time each quote is located in the document text (whitespace
differences ignored) and becomes a character span. Quotes survive
re-ingestion and re-chunking; raw offsets would not.

A quote that cannot be found, or is found more than once, is an error in
the query set and is reported, never silently skipped.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

CATEGORIES = {"single_document", "exception", "cross_document", "temporal", "unanswerable"}
STATUSES = {"draft-unreviewed", "reviewed", "adjudicated"}


@dataclass
class GoldSpan:
    doc_id: str
    start: int
    end: int
    quote: str


@dataclass
class Query:
    query_id: str
    query: str
    category: str
    answerable: bool
    difficulty: str
    gold: List[Dict[str, str]]
    reference_answer: str
    provenance: Dict[str, str]
    split: Optional[str] = None
    spans: List[GoldSpan] = field(default_factory=list)


def load_queries(path: str) -> List[Query]:
    out: List[Query] = []
    seen = set()
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            d = json.loads(line)
            q = Query(**{k: d.get(k) for k in Query.__dataclass_fields__ if k != "spans"})
            problems = validate(q)
            if problems:
                raise ValueError(f"{path}:{n} {q.query_id}: {'; '.join(problems)}")
            if q.query_id in seen:
                raise ValueError(f"{path}:{n} duplicate query_id {q.query_id}")
            seen.add(q.query_id)
            out.append(q)
    return out


def validate(q: Query) -> List[str]:
    p = []
    if q.category not in CATEGORIES:
        p.append(f"category {q.category!r} not in {sorted(CATEGORIES)}")
    if q.answerable and not q.gold:
        p.append("answerable query needs gold evidence")
    if not q.answerable and q.gold:
        p.append("unanswerable query must have no gold evidence")
    if (q.category == "unanswerable") == bool(q.answerable):
        p.append("category 'unanswerable' iff answerable is false")
    if (q.provenance or {}).get("status") not in STATUSES:
        p.append(f"provenance.status must be one of {sorted(STATUSES)}")
    for g in q.gold or []:
        if not g.get("doc_id") or not g.get("quote"):
            p.append("each gold item needs doc_id and quote")
    return p


def _normalise(text: str) -> Tuple[str, List[int]]:
    """Collapse whitespace runs to one space; return the string and, for each
    output character, its index in the original."""
    out_chars: List[str] = []
    index: List[int] = []
    prev_space = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if prev_space:
                continue
            out_chars.append(" ")
            index.append(i)
            prev_space = True
        else:
            out_chars.append(ch)
            index.append(i)
            prev_space = False
    return "".join(out_chars), index


_norm_cache: Dict[str, Tuple[str, List[int]]] = {}


def find_quote(doc_text: str, quote: str, cache_key: Optional[str] = None) -> List[Tuple[int, int]]:
    if cache_key and cache_key in _norm_cache:
        norm, idx = _norm_cache[cache_key]
    else:
        norm, idx = _normalise(doc_text)
        if cache_key:
            _norm_cache[cache_key] = (norm, idx)
    q, _ = _normalise(quote.strip())
    hits = []
    for m in re.finditer(re.escape(q), norm):
        s, e = idx[m.start()], idx[m.end() - 1] + 1
        hits.append((s, e))
    return hits


def resolve_spans(queries: List[Query], docs) -> List[str]:
    """Fill ``q.spans``. Returns a list of problems (missing doc, quote not
    found, quote ambiguous)."""
    problems = []
    for q in queries:
        q.spans = []
        for g in q.gold or []:
            d = docs.get(g["doc_id"])
            if d is None:
                problems.append(f"{q.query_id}: doc_id {g['doc_id']} not in corpus")
                continue
            hits = find_quote(d.text, g["quote"], cache_key=d.doc_id)
            if not hits:
                problems.append(f"{q.query_id}: quote not found in {g['doc_id']}: {g['quote'][:60]!r}")
                continue
            if len(hits) > 1 and "occurrence" not in g:
                problems.append(f"{q.query_id}: quote occurs {len(hits)} times in {g['doc_id']}; "
                                "lengthen it or add \"occurrence\": n (1-based)")
                continue
            s, e = hits[int(g.get("occurrence", 1)) - 1]
            q.spans.append(GoldSpan(g["doc_id"], s, e, g["quote"]))
    return problems
