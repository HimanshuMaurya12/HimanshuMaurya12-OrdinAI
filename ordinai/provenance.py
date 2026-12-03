"""Provenance parser and strict refusal (build plan step 7).

The generator is asked for JSON: a list of sentences, each citing passage
labels (P1, P2, ...). This module parses that output and checks it:

* every sentence cites at least one label,
* every cited label was actually passed to the model,
* (diagnostic only) how many of the sentence's content words appear in the
  cited passages, as a cheap flag for unsupported claims.

Policy ``strict`` (default): any uncited sentence or invalid citation turns
the whole answer into a structured refusal, with the reason recorded.
Policy ``lenient``: offending sentences are dropped and listed.

The rendered Markdown cites ``[Source: <file>, <section>]`` per sentence,
which is the sentence-level citation the ALP report describes.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

from .bm25 import tokenize
from .prompts import REFUSAL_TEXT

LABEL = re.compile(r"^P\d+$")


@dataclass
class CheckedSentence:
    text: str
    citations: List[str]
    valid: bool
    problem: Optional[str] = None
    support_overlap: Optional[float] = None  # share of content words found in cited passages


@dataclass
class ProvenanceResult:
    status: str                       # "answer" | "refusal" | "invalid"
    answer_type_declared: Optional[str]
    sentences: List[CheckedSentence] = field(default_factory=list)
    dropped: List[CheckedSentence] = field(default_factory=list)
    refusal_reason: Optional[str] = None
    parse_error: Optional[str] = None
    markdown: str = ""

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def extract_json(text: str) -> Dict[str, object]:
    """Parse the first JSON object in ``text``; tolerates ```json fences."""
    s = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, flags=re.DOTALL)
    if fence:
        s = fence.group(1)
    start = s.find("{")
    if start < 0:
        raise ValueError("no JSON object in output")
    obj, _ = json.JSONDecoder().raw_decode(s[start:])
    if not isinstance(obj, dict):
        raise ValueError("top-level JSON is not an object")
    return obj


def _overlap(sentence: str, cited_texts: Sequence[str]) -> float:
    words = {t for t in tokenize(sentence) if not t.isdigit() or len(t) > 1}
    if not words:
        return 1.0
    pool = set()
    for t in cited_texts:
        pool.update(tokenize(t))
    return len(words & pool) / len(words)


def check(output_text: str, passages, policy: str = "strict") -> ProvenanceResult:
    by_label = {p.label: p for p in passages}
    try:
        obj = extract_json(output_text)
    except (ValueError, json.JSONDecodeError) as e:
        res = ProvenanceResult(status="refusal", answer_type_declared=None,
                               refusal_reason="Model output was not valid provenance JSON.",
                               parse_error=str(e))
        res.markdown = render(res, by_label)
        return res

    declared = obj.get("answer_type")
    raw = obj.get("sentences") or []
    reason = obj.get("refusal_reason")
    if declared == "refusal":
        res = ProvenanceResult(status="refusal", answer_type_declared="refusal",
                               refusal_reason=str(reason or "No passage answers the question."))
        res.markdown = render(res, by_label)
        return res

    checked: List[CheckedSentence] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        cites = [str(c).strip() for c in (item.get("citations") or []) if str(c).strip()]
        if not text:
            continue
        problem = None
        if not cites:
            problem = "uncited"
        else:
            bad = [c for c in cites if not LABEL.match(c) or c not in by_label]
            if bad:
                problem = f"cites unknown passage(s): {', '.join(bad)}"
        cited_texts = [by_label[c].text for c in cites if c in by_label]
        checked.append(CheckedSentence(text=text, citations=cites, valid=problem is None,
                                       problem=problem,
                                       support_overlap=round(_overlap(text, cited_texts), 3)
                                       if cited_texts else None))

    bad = [c for c in checked if not c.valid]
    good = [c for c in checked if c.valid]
    if not checked:
        res = ProvenanceResult(status="refusal", answer_type_declared=declared,
                               refusal_reason="The model returned no sentences.")
    elif bad and policy == "strict":
        res = ProvenanceResult(status="refusal", answer_type_declared=declared, sentences=checked,
                               refusal_reason=f"{len(bad)} of {len(checked)} sentences failed the "
                                              "citation check, so the answer was withheld.")
    elif bad:  # lenient
        res = ProvenanceResult(status="answer" if good else "refusal", answer_type_declared=declared,
                               sentences=good, dropped=bad,
                               refusal_reason=None if good else "Every sentence failed the citation check.")
    else:
        res = ProvenanceResult(status="answer", answer_type_declared=declared, sentences=good)
    res.markdown = render(res, by_label)
    return res


def render(res: ProvenanceResult, by_label) -> str:
    if res.status != "answer":
        why = f" ({res.refusal_reason})" if res.refusal_reason else ""
        return f"{REFUSAL_TEXT}{why}"
    lines = []
    for s in res.sentences:
        refs = []
        for c in s.citations:
            p = by_label.get(c)
            if p is None:
                continue
            ref = p.source_file + (f", {p.section}" if p.section else "")
            if ref not in refs:
                refs.append(ref)
        tag = " ".join(f"[Source: {r}]" for r in refs)
        lines.append(f"- {s.text} {tag}".rstrip())
    if res.dropped:
        lines.append(f"\n_{len(res.dropped)} sentence(s) removed: no valid citation._")
    return "\n".join(lines)
