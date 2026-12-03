"""Corpus loading and manifest (build plan step 1).

The ingestion script writes one cleaned JSON per document, shaped
``[{"text": "..."}]``, to the ``OrdinAI_Cleaned_JSONs`` Drive folder. This
module reads that folder, gives every document a stable ``doc_id`` and writes
a manifest. Issuer and issue date are inferred from the file name and the
first page; both are marked as inferred in the manifest so a human can
correct them.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

# Order matters: the first pattern that matches the file name (or, failing
# that, the letterhead, i.e. the first 400 characters of text) wins.
# Acronyms are matched between non-alphanumerics, so "RBI_Master..." matches.
ISSUER_PATTERNS = [
    ("RBI", r"(?<![A-Za-z0-9])RBI(?![A-Za-z0-9])|Reserve[ _-]Bank"),
    ("SEBI", r"(?<![A-Za-z0-9])SEBI(?![A-Za-z0-9])|Securities and Exchange Board"),
    ("IRDAI", r"(?<![A-Za-z0-9])IRDAI?(?![A-Za-z0-9])|Insurance Regulatory"),
    ("MCA", r"(?<![A-Za-z0-9])MCA(?![A-Za-z0-9])|Ministry of Corporate Affairs"),
    ("PFRDA", r"(?<![A-Za-z0-9])PFRDA(?![A-Za-z0-9])|Pension Fund Regulatory"),
    ("NPCI", r"(?<![A-Za-z0-9])NPCI(?![A-Za-z0-9])|National Payments Corporation"),
    ("CDSL", r"(?<![A-Za-z0-9])CDSL(?![A-Za-z0-9])|Central Depository Services"),
    ("NSDL", r"(?<![A-Za-z0-9])NSDL(?![A-Za-z0-9])"),
    ("NCLT", r"(?<![A-Za-z0-9])NCLT(?![A-Za-z0-9])|National Company Law Tribunal"),
    ("NFRA", r"(?<![A-Za-z0-9])NFRA(?![A-Za-z0-9])|National Financial Reporting Authority"),
    ("ICAI", r"(?<![A-Za-z0-9])ICAI(?![A-Za-z0-9])|Institute of Chartered Accountants"),
    ("BSE", r"(?<![A-Za-z0-9])BSE(?![A-Za-z0-9])|Bombay Stock Exchange"),
    ("NSE", r"(?<![A-Za-z0-9])NSE(?![A-Za-z0-9])|National Stock Exchange"),
]

# Company annual reports in the corpus are not regulatory text; keep them
# flagged so evaluation can include them as distractors or drop them.
ANNUAL_REPORT_PATTERN = r"annual[ _-]?report|integrated[ _-]?report"

MONTHS = ("January|February|March|April|May|June|July|August|September|"
          "October|November|December")
DATE_PATTERNS = [
    re.compile(rf"\b({MONTHS})\s+(\d{{1,2}}),\s*(\d{{4}})\b"),
    re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({MONTHS}),?\s+(\d{{4}})\b"),
]
MONTH_NUM = {m: i + 1 for i, m in enumerate(MONTHS.split("|"))}


@dataclass
class Document:
    doc_id: str
    source_file: str
    title: str
    issuer: str
    issue_date: Optional[str]
    is_regulatory: bool
    text: str
    sha256_text: str
    path: str

    @property
    def n_chars(self) -> int:
        return len(self.text)


def slugify(stem: str, max_len: int = 60) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")
    return s[:max_len].rstrip("-") or "doc"


def make_doc_id(source_file: str) -> str:
    """Stable, readable id: slug of the file stem plus 8 hex chars of its hash.

    The hash keeps ids unique when two long names share a prefix. It is
    computed on the stem, so ``x.pdf`` and ``x.json`` map to the same id,
    which lets the v1 Qdrant payload (``source_file`` = raw file name) be
    matched to the cleaned JSON.
    """
    stem = Path(source_file).stem
    h = hashlib.sha1(stem.encode("utf-8")).hexdigest()[:8]
    return f"{slugify(stem)}-{h}"


def infer_issuer(name: str, text: str) -> str:
    for issuer, pat in ISSUER_PATTERNS:
        if re.search(pat, name, flags=re.IGNORECASE):
            return issuer
    head = text[:400]
    for issuer, pat in ISSUER_PATTERNS:
        if re.search(pat, head, flags=re.IGNORECASE):
            return issuer
    return "UNKNOWN"


def infer_issue_date(text: str) -> Optional[str]:
    """First full date in the first 3,000 characters, as YYYY-MM-DD."""
    head = text[:3000]
    best = None
    for pat in DATE_PATTERNS:
        m = pat.search(head)
        if not m:
            continue
        g = m.groups()
        if g[0] in MONTH_NUM:
            month, day, year = MONTH_NUM[g[0]], int(g[1]), int(g[2])
        else:
            day, month, year = int(g[0]), MONTH_NUM[g[1]], int(g[2])
        if not (1 <= day <= 31 and 1900 <= year <= 2100):
            continue
        if best is None or m.start() < best[0]:
            best = (m.start(), f"{year:04d}-{month:02d}-{day:02d}")
    return best[1] if best else None


def read_cleaned_json(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        parts = [d.get("text", "") for d in data if isinstance(d, dict)]
        return "\n\n".join(p for p in parts if p)
    if isinstance(data, dict):
        return data.get("text", "")
    raise ValueError(f"Unexpected JSON shape in {path}")


def load_document(path: Path) -> Document:
    text = read_cleaned_json(path)
    name = path.name
    issuer = infer_issuer(name, text)
    is_ar = bool(re.search(ANNUAL_REPORT_PATTERN, name, flags=re.IGNORECASE))
    return Document(
        doc_id=make_doc_id(name),
        source_file=name,
        title=path.stem,
        issuer=issuer,
        issue_date=infer_issue_date(text),
        is_regulatory=(issuer != "UNKNOWN" and not is_ar),
        text=text,
        sha256_text=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        path=str(path),
    )


def iter_corpus(corpus_dir: str, limit: Optional[int] = None) -> Iterator[Document]:
    paths = sorted(Path(corpus_dir).glob("*.json"))
    for i, p in enumerate(paths):
        if limit is not None and i >= limit:
            break
        try:
            doc = load_document(p)
        except (ValueError, json.JSONDecodeError) as e:
            print(f"[corpus] skipping {p.name}: {e}")
            continue
        if not doc.text.strip():
            print(f"[corpus] skipping {p.name}: empty text")
            continue
        yield doc


def load_corpus(corpus_dir: str, limit: Optional[int] = None) -> Dict[str, Document]:
    docs: Dict[str, Document] = {}
    for d in iter_corpus(corpus_dir, limit):
        if d.doc_id in docs:
            raise ValueError(f"doc_id collision: {d.doc_id} ({d.source_file})")
        docs[d.doc_id] = d
    return docs


MANIFEST_FIELDS = ["doc_id", "source_file", "title", "issuer", "issue_date",
                   "is_regulatory", "n_chars", "sha256_text", "source_url",
                   "inferred_fields"]


def write_manifest(docs: Iterable[Document], out_path: str) -> int:
    """Write a CSV manifest. ``source_url`` is left blank: neither the cleaned
    JSONs nor the v1 payload record it, so it has to be filled by hand or by a
    re-ingestion that keeps the URL (``add_new_doc.py`` now does)."""
    n = 0
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for d in docs:
            row = {k: v for k, v in asdict(d).items() if k in MANIFEST_FIELDS}
            row["n_chars"] = d.n_chars
            row["source_url"] = ""
            row["inferred_fields"] = "issuer;issue_date;is_regulatory"
            w.writerow(row)
            n += 1
    return n


def read_manifest(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
