"""Section parser for RBI / SEBI style directions (build plan step 10).

Master Directions and circulars number their paragraphs ``1.``, ``2.`` ...
at the start of a line, often with a heading on the same line
("13. Due Diligence for PA"), and group them into chapters and annexes.
A table of contents and a cover letter also contain numbers, so a naive
regex finds many false headings. We keep only the longest run of
consecutively numbered line-start headings (1, 2, 3, ... in document order),
which skips the cover letter's "2." / "3." and the contents list, then add
"Chapter" and "Annex" lines as boundaries.

Each section runs from its heading to the next heading. Text before the
first heading becomes a "Preamble" section. Very short sections (below
``min_chars``) are merged into the next one so a heading line alone never
becomes a parent.

If fewer than ``min_sections`` numbered headings are found the parser
returns ``[]`` and the caller falls back to character chunking.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

NUMBERED = re.compile(r"(?m)^[ \t]*(\d{1,3})\.(?=[ \t]|$)([^\n]*)")
CHAPTER = re.compile(r"(?mi)^[ \t]*(chapter[ \t]+[ivxlcdm\d]+\b[^\n]{0,100})$")
ANNEX = re.compile(r"(?mi)^[ \t]*((?:annex(?:ure)?|appendix|schedule)[ \t]*[-–:]?[ \t]*[ivxlcdm\d]*\b[^\n]{0,100})$")


@dataclass
class Section:
    label: str
    start: int
    end: int
    number: int = 0  # 0 for preamble / chapter / annex boundaries


DOT_LEADERS = re.compile(r"\.{4,}|…{2,}|(\. ){4,}")
NEXT_LINE = re.compile(r"\s*\n\s*([^\n]{1,200})")


def _numbered_candidates(text: str) -> List[Tuple[int, int, str]]:
    out = []
    for m in NUMBERED.finditer(text):
        num = m.group(1)
        title = (m.group(2) or "").strip()[:120]
        if not title:
            # "1." alone on a line: the heading (or a contents entry) is on the next line.
            nxt = NEXT_LINE.match(text, m.end())
            if nxt:
                line = nxt.group(1).strip()
                if DOT_LEADERS.search(line):
                    continue
                if len(line) <= 80 and not line.endswith((".", ",", ";", ":")):
                    title = line
        # A line that is only a list of numbers ("1. 2. 3. 4.") is a contents line.
        if title and re.fullmatch(r"(\d{1,3}\.\s*)+", title):
            continue
        # Contents entries use dot leaders: "15. Standing Sub-Group ........ 42"
        if DOT_LEADERS.search(title):
            continue
        out.append((m.start(), int(num), f"{num}. {title}".strip()))
    return out


def _longest_consecutive_run(cands: List[Tuple[int, int, str]]) -> List[Tuple[int, int, str]]:
    """Longest subsequence (in order) whose numbers go n, n+1, n+2, ...
    starting at 1. Dynamic programming over candidates."""
    best_len: List[int] = [0] * len(cands)
    prev: List[int] = [-1] * len(cands)
    best_by_num: Dict[int, int] = {}  # number -> index of best chain ending there so far
    for i, (_, n, _) in enumerate(cands):
        if n == 1:
            best_len[i], prev[i] = 1, -1
        elif (n - 1) in best_by_num:
            j = best_by_num[n - 1]
            best_len[i], prev[i] = best_len[j] + 1, j
        else:
            continue
        if n not in best_by_num or best_len[i] > best_len[best_by_num[n]]:
            best_by_num[n] = i
    if not any(best_len):
        return []
    end = max(range(len(cands)), key=lambda i: best_len[i])
    chain = []
    while end != -1:
        chain.append(cands[end])
        end = prev[end]
    return list(reversed(chain))


def split_sections(text: str, min_chars: int = 200, min_sections: int = 3) -> List[Section]:
    run = _longest_consecutive_run(_numbered_candidates(text))
    if len(run) < min_sections:
        return []
    first = run[0][0]
    bounds: List[Tuple[int, str, int]] = [(pos, label, num) for pos, num, label in run]
    for rx in (CHAPTER, ANNEX):
        for m in rx.finditer(text):
            # Chapters listed in a table of contents come before the first
            # numbered section; only keep boundaries inside the body.
            if m.start() > first and not DOT_LEADERS.search(m.group(1)):
                bounds.append((m.start(), m.group(1).strip()[:120], 0))
    bounds.sort(key=lambda b: b[0])

    sections: List[Section] = []
    if first > 0 and text[:first].strip():
        sections.append(Section("Preamble", 0, first, 0))
    for i, (pos, label, num) in enumerate(bounds):
        end = bounds[i + 1][0] if i + 1 < len(bounds) else len(text)
        sections.append(Section(label, pos, end, num))

    # Merge short sections forward so a bare heading never stands alone.
    merged: List[Section] = []
    carry = None
    for s in sections:
        if carry is not None:
            label = f"{carry.label} / {s.label}" if carry.number else s.label
            s = Section(label[:200], carry.start, s.end, carry.number or s.number)
            carry = None
        if len(text[s.start:s.end].strip()) < min_chars:
            carry = s
            continue
        merged.append(s)
    if carry is not None:
        if merged:
            last = merged[-1]
            label = f"{last.label} / {carry.label}" if carry.number else last.label
            merged[-1] = Section(label[:200], last.start, carry.end, last.number)
        else:
            merged.append(carry)
    return merged
