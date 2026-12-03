"""Parent/child chunking with character offsets (build plan steps 2 and 10).

Every chunk carries ``start``/``end`` offsets into its document's text, so
gold evidence written as character spans (or as quotes resolved to spans)
can be scored against any chunking: v1's 2,000/400-character parents and
children, B1's flat chunks, or section-aware parents.

The character splitter uses ``langchain_text_splitters`` when it is
installed, which is what v1 used, so ``strategy="char"`` reproduces v1's
chunk boundaries. ``_PortedRecursiveSplitter`` is a line-by-line port of the
same algorithm, used when langchain is missing (tests, minimal installs);
``tests/test_chunking.py`` checks the two agree whenever both are present.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .config import ChunkingConfig
from .sections import Section, split_sections

DEFAULT_SEPARATORS = ["\n\n", "\n", " ", ""]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source_file: str
    level: str  # "parent" or "child"
    start: int
    end: int
    text: str
    parent_id: Optional[str] = None
    section: Optional[str] = None  # e.g. "13. Due Diligence for PA"
    meta: Dict[str, object] = field(default_factory=dict)


# ----------------------------------------------------------------------------
# Splitter
# ----------------------------------------------------------------------------
class _PortedRecursiveSplitter:
    """Port of langchain_text_splitters.RecursiveCharacterTextSplitter with
    its defaults (keep_separator=True i.e. "start", strip_whitespace=True,
    length_function=len, literal separators)."""

    def __init__(self, chunk_size: int, chunk_overlap: int,
                 separators: Optional[Sequence[str]] = None):
        if chunk_overlap > chunk_size:
            raise ValueError("chunk_overlap must not exceed chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = list(separators or DEFAULT_SEPARATORS)

    @staticmethod
    def _split_with_regex(text: str, separator: str) -> List[str]:
        if separator:
            parts = re.split(f"({separator})", text)
            splits = [parts[i] + parts[i + 1] for i in range(1, len(parts), 2)]
            if len(parts) % 2 == 0:
                splits += parts[-1:]
            splits = [parts[0]] + splits
        else:
            splits = list(text)
        return [s for s in splits if s != ""]

    @staticmethod
    def _join(docs: List[str], separator: str) -> Optional[str]:
        text = separator.join(docs).strip()
        return text or None

    def _merge(self, splits: List[str], separator: str) -> List[str]:
        sep_len = len(separator)
        docs: List[str] = []
        current: List[str] = []
        total = 0
        for d in splits:
            n = len(d)
            if total + n + (sep_len if current else 0) > self.chunk_size:
                if current:
                    doc = self._join(current, separator)
                    if doc is not None:
                        docs.append(doc)
                    while total > self.chunk_overlap or (
                        total + n + (sep_len if current else 0) > self.chunk_size and total > 0
                    ):
                        total -= len(current[0]) + (sep_len if len(current) > 1 else 0)
                        current = current[1:]
            current.append(d)
            total += n + (sep_len if len(current) > 1 else 0)
        doc = self._join(current, separator)
        if doc is not None:
            docs.append(doc)
        return docs

    def _split(self, text: str, separators: List[str]) -> List[str]:
        final: List[str] = []
        separator = separators[-1]
        new_separators: List[str] = []
        for i, s in enumerate(separators):
            if s == "":
                separator = s
                break
            if re.search(re.escape(s), text):
                separator = s
                new_separators = separators[i + 1:]
                break
        splits = self._split_with_regex(text, re.escape(separator))
        good: List[str] = []
        for s in splits:
            if len(s) < self.chunk_size:
                good.append(s)
            else:
                if good:
                    final.extend(self._merge(good, ""))
                    good = []
                if not new_separators:
                    final.append(s)
                else:
                    final.extend(self._split(s, new_separators))
        if good:
            final.extend(self._merge(good, ""))
        return final

    def split_text(self, text: str) -> List[str]:
        return self._split(text, self.separators)


def make_splitter(chunk_size: int, chunk_overlap: int, prefer_langchain: bool = True):
    if prefer_langchain:
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            return RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        except ImportError:
            pass
    return _PortedRecursiveSplitter(chunk_size, chunk_overlap)


def splitter_name(prefer_langchain: bool = True) -> str:
    if prefer_langchain:
        try:
            import langchain_text_splitters  # noqa: F401
            return "langchain_text_splitters.RecursiveCharacterTextSplitter"
        except ImportError:
            pass
    return "ordinai.chunking._PortedRecursiveSplitter"


def locate(text: str, pieces: List[str], overlap: int, base: int = 0) -> List[Tuple[int, int]]:
    """Find each piece's (start, end) in ``text``.

    Same rule langchain uses for ``add_start_index``: search from the previous
    start plus its length minus the overlap, then fall back to searching from
    the previous start. Pieces come from the splitter and are exact
    substrings, so a miss means the text changed underneath us.
    """
    spans: List[Tuple[int, int]] = []
    prev_start, prev_len = -1, 0
    for p in pieces:
        offset = max(0, prev_start + prev_len - overlap) if prev_start >= 0 else 0
        idx = text.find(p, offset)
        if idx < 0:
            idx = text.find(p, max(0, prev_start))
        if idx < 0:
            idx = text.find(p)
        if idx < 0:
            raise ValueError("chunk text not found in source text")
        spans.append((base + idx, base + idx + len(p)))
        prev_start, prev_len = idx, len(p)
    return spans


# ----------------------------------------------------------------------------
# Strategies
# ----------------------------------------------------------------------------
def _children_for(parent: Chunk, cfg: ChunkingConfig, prefer_langchain: bool) -> List[Chunk]:
    splitter = make_splitter(cfg.child_chars, cfg.child_overlap, prefer_langchain)
    pieces = splitter.split_text(parent.text)
    spans = locate(parent.text, pieces, cfg.child_overlap, base=parent.start)
    out = []
    for c_i, (piece, (s, e)) in enumerate(zip(pieces, spans)):
        out.append(Chunk(
            chunk_id=f"{parent.chunk_id}_c{c_i}", doc_id=parent.doc_id,
            source_file=parent.source_file, level="child", start=s, end=e,
            text=piece, parent_id=parent.chunk_id, section=parent.section,
        ))
    return out


def _char_parents(doc_id: str, source_file: str, text: str, cfg: ChunkingConfig,
                  prefer_langchain: bool, size: int, overlap: int,
                  base: int = 0, section: Optional[str] = None,
                  start_index: int = 0) -> List[Chunk]:
    splitter = make_splitter(size, overlap, prefer_langchain)
    pieces = splitter.split_text(text)
    spans = locate(text, pieces, overlap, base=base)
    return [
        Chunk(chunk_id=f"{doc_id}_p{start_index + i}", doc_id=doc_id, source_file=source_file,
              level="parent", start=s, end=e, text=p, section=section)
        for i, (p, (s, e)) in enumerate(zip(pieces, spans))
    ]


def _section_parents(doc_id: str, source_file: str, text: str, cfg: ChunkingConfig,
                     prefer_langchain: bool) -> Tuple[List[Chunk], bool]:
    sections = split_sections(text, min_chars=cfg.min_section_chars)
    if not sections:
        return _char_parents(doc_id, source_file, text, cfg, prefer_langchain,
                             cfg.parent_chars, cfg.parent_overlap), False
    parents: List[Chunk] = []
    for sec in sections:
        body = text[sec.start:sec.end]
        stripped = body.strip()
        if not stripped:
            continue
        lead = len(body) - len(body.lstrip())
        s, e = sec.start + lead, sec.start + lead + len(stripped)
        if len(stripped) <= cfg.max_section_chars:
            parents.append(Chunk(chunk_id=f"{doc_id}_p{len(parents)}", doc_id=doc_id,
                                 source_file=source_file, level="parent", start=s, end=e,
                                 text=stripped, section=sec.label))
        else:
            parents.extend(_char_parents(doc_id, source_file, stripped, cfg, prefer_langchain,
                                         cfg.parent_chars, cfg.parent_overlap, base=s,
                                         section=sec.label, start_index=len(parents)))
    return parents, True


def chunk_document(doc_id: str, source_file: str, text: str, cfg: ChunkingConfig,
                   prefer_langchain: bool = True) -> Tuple[List[Chunk], List[Chunk]]:
    """Return (parents, children). For "flat", children are the parents."""
    if cfg.strategy == "flat":
        flat = _char_parents(doc_id, source_file, text, cfg, prefer_langchain,
                             cfg.flat_chars, cfg.flat_overlap)
        return flat, flat
    if cfg.strategy == "section":
        parents, used = _section_parents(doc_id, source_file, text, cfg, prefer_langchain)
        for p in parents:
            p.meta["section_parsed"] = used
    else:
        parents = _char_parents(doc_id, source_file, text, cfg, prefer_langchain,
                                cfg.parent_chars, cfg.parent_overlap)
    children: List[Chunk] = []
    for p in parents:
        children.extend(_children_for(p, cfg, prefer_langchain))
    return parents, children
