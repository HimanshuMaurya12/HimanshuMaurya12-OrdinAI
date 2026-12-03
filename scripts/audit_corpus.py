"""Corpus audit (build plan step 1).

    python scripts/audit_corpus.py --corpus /path/to/OrdinAI_Cleaned_JSONs --out data/manifest.csv
    python scripts/audit_corpus.py --qdrant-collection ordinai_finance        # needs QDRANT_URL / QDRANT_API_KEY

* ``--corpus``: writes the manifest, prints documents per issuer and lists
  groups of files whose text is identical (whitespace ignored).
* ``--qdrant-collection``: reads the collection's point count and its distinct
  ``source_file`` values (read-only scroll, payload key only), and, if
  ``--corpus`` is also given, lists files that are in one but not the other.
  This answers whether the v1 collection holds documents never saved to the
  cleaned-JSON folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ordinai.config import IndexConfig  # noqa: E402
from ordinai.corpus import load_corpus, make_doc_id, write_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus")
    ap.add_argument("--out", default="data/manifest.csv")
    ap.add_argument("--qdrant-collection")
    ap.add_argument("--report", default="data/audit.json")
    args = ap.parse_args()
    report = {}

    docs = {}
    if args.corpus:
        docs = load_corpus(args.corpus)
        n = write_manifest(docs.values(), args.out)
        issuers = Counter(d.issuer for d in docs.values())
        # The Drive folder holds the same document under several prefixes
        # (e.g. SEBI_, SEBI_Circulars_, SEBI_Orders_, SEBI_Regulations_).
        # Duplicates inflate the document count and can fill every top-k
        # slot with copies of one text, so list them.
        by_hash = {}
        for d in docs.values():
            norm = hashlib.sha256(" ".join(d.text.split()).encode("utf-8")).hexdigest()
            by_hash.setdefault(norm, []).append(d.source_file)
        dup_groups = sorted((sorted(v) for v in by_hash.values() if len(v) > 1), key=len, reverse=True)
        report["corpus"] = {
            "distinct_texts": len(by_hash),
            "duplicate_groups": dup_groups,
            "folder": args.corpus, "documents": n,
            "by_issuer": dict(issuers.most_common()),
            "non_regulatory": sorted(d.source_file for d in docs.values() if not d.is_regulatory),
            "total_chars": sum(d.n_chars for d in docs.values()),
            "undated": sum(1 for d in docs.values() if not d.issue_date),
        }
        print(f"manifest: {n} documents -> {args.out}")
        for k, v in issuers.most_common():
            print(f"  {k:8s} {v}")
        print(f"  {len(by_hash)} distinct texts; {sum(len(g) - 1 for g in dup_groups)} exact duplicates "
              f"in {len(dup_groups)} groups (whitespace ignored)")

    if args.qdrant_collection:
        from ordinai.store import QdrantStore

        vs = QdrantStore(IndexConfig(collection=args.qdrant_collection))
        points = vs.count()
        files = Counter(str(p.get("source_file")) for p in vs.scroll_payloads(["source_file"]))
        vs.close()
        report["qdrant"] = {"collection": args.qdrant_collection, "points": points,
                            "distinct_source_files": len(files),
                            "points_per_file_top20": dict(files.most_common(20))}
        print(f"qdrant {args.qdrant_collection}: {points} points, {len(files)} distinct source_file values")
        if docs:
            in_q = {make_doc_id(f) for f in files}
            in_c = set(docs)
            report["qdrant"]["only_in_qdrant"] = sorted(f for f in files if make_doc_id(f) not in in_c)
            report["qdrant"]["only_in_corpus"] = sorted(docs[d].source_file for d in in_c - in_q)
            print(f"  only in Qdrant: {len(report['qdrant']['only_in_qdrant'])}, "
                  f"only in the folder: {len(report['qdrant']['only_in_corpus'])}")

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"report -> {args.report}")


if __name__ == "__main__":
    main()
