"""BM25 over chunks (baseline B2 and the sparse half of hybrid search, step 8).

Pure Python with an inverted index, so it needs no extra dependency and its
scores are fully reproducible. Okapi BM25 with k1=1.5, b=0.75 and Lucene's
IDF, log(1 + (N - n + 0.5) / (n + 0.5)), which stays positive for common
terms. For corpora much larger than v1's, swap in ``bm25s`` behind the same
``search`` interface.

Tokenisation keeps regulatory identifiers intact: circular numbers such as
``DPSS.CO.PD.No.1810/02.14.008/2019-20`` are indexed both as the whole
identifier and as their parts, so an exact reference in a query matches.
"""

from __future__ import annotations

import gzip
import json
import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

WORD = re.compile(r"[a-z0-9]+")
IDENT = re.compile(r"[A-Za-z0-9]+(?:[./\-][A-Za-z0-9]+){2,}")
STOP = frozenset("""a an and are as at be by for from has have in is it its of on or
that the to was were will with shall this these those which such any all may
""".split())


def tokenize(text: str) -> List[str]:
    toks = [t for t in WORD.findall(text.lower()) if t not in STOP]
    toks.extend(m.group(0).lower() for m in IDENT.finditer(text))
    return toks


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids: List[str] = []
        self.doc_len: List[int] = []
        self.postings: Dict[str, List[Tuple[int, int]]] = {}
        self.idf: Dict[str, float] = {}
        self.avgdl = 0.0

    def build(self, items: Iterable[Tuple[str, str]]) -> "BM25Index":
        postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for i, (cid, text) in enumerate(items):
            tf = Counter(tokenize(text))
            self.ids.append(cid)
            self.doc_len.append(sum(tf.values()))
            for term, n in tf.items():
                postings[term].append((i, n))
        self.postings = dict(postings)
        n_docs = len(self.ids)
        self.avgdl = (sum(self.doc_len) / n_docs) if n_docs else 0.0
        self.idf = {t: math.log(1 + (n_docs - len(p) + 0.5) / (len(p) + 0.5))
                    for t, p in self.postings.items()}
        return self

    def search(self, query: str, k: int = 10) -> List[Tuple[str, float]]:
        if not self.ids:
            return []
        scores: Dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for i, tf in plist:
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                scores[i] += idf * tf * (self.k1 + 1) / denom
        top = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
        return [(self.ids[i], s) for i, s in top]

    def save(self, path: str) -> None:
        data = {"k1": self.k1, "b": self.b, "ids": self.ids, "doc_len": self.doc_len,
                "postings": self.postings}
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        idx = cls(data["k1"], data["b"])
        idx.ids, idx.doc_len = data["ids"], data["doc_len"]
        idx.postings = {t: [tuple(x) for x in p] for t, p in data["postings"].items()}
        n = len(idx.ids)
        idx.avgdl = (sum(idx.doc_len) / n) if n else 0.0
        idx.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in idx.postings.items()}
        return idx


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = 60) -> List[Tuple[str, float]]:
    """Reciprocal rank fusion (Cormack et al., 2009): score = sum 1/(k + rank)."""
    scores: Dict[str, float] = defaultdict(float)
    first_seen: Dict[str, int] = {}
    order = 0
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] += 1.0 / (k + rank)
            if cid not in first_seen:
                first_seen[cid] = order
                order += 1
    return sorted(scores.items(), key=lambda x: (-x[1], first_seen[x[0]]))
