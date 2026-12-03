# Query sets

## `draft_v0.jsonl`: newly built, not reviewed, not for reporting

22 queries written on 3 Dec 2026 by an AI assistant (Claude) from **four**
documents sampled from `OrdinAI_Cleaned_JSONs`. They are **not** the 60
queries behind Table 5 of the ALP report, which could not be found, and they
have not been checked by a person. Every record has
`provenance.status = "draft-unreviewed"`, and `eval/run_eval.py` refuses to
score them without `--allow-draft`.

Use them to test the pipeline end to end and as a template. Before any number
from them goes into the paper, a human annotator must, for each query:

1. Confirm the question is natural and unambiguous.
2. Confirm the gold quote is the right evidence and is complete; add quotes
   for any other clause needed to answer.
3. Rewrite the reference answer if needed.
4. For `unanswerable` queries, confirm against the **full** corpus that no
   document answers them (they were only checked against the 4 sample files).
5. Set `provenance.status` to `reviewed` and add the annotator's initials in
   `provenance.notes`.

Known gaps: 0 temporal queries (no base circular + amendment pair in the
sample), and only 1 weak cross-document query. The target set (draft section
5.3) is 150 queries: 40 single-document, 30 exception, 30 cross-document,
20 temporal, 30 unanswerable.

| Category | Draft count | Target |
|---|---|---|
| single_document | 14 | 40 |
| exception | 5 | 30 |
| cross_document | 1 | 30 |
| temporal | 0 | 20 |
| unanswerable | 2 | 30 |

## Record schema (one JSON object per line)

```json
{
  "query_id": "q001",
  "query": "What minimum net worth must ...?",
  "category": "single_document | exception | cross_document | temporal | unanswerable",
  "answerable": true,
  "difficulty": "easy | medium | hard",
  "gold": [{"doc_id": "<from data/manifest.csv>", "source_file": "<file name>", "quote": "<exact text>"}],
  "reference_answer": "<written by the annotator>",
  "provenance": {"status": "draft-unreviewed | reviewed | adjudicated", "author": "...", "notes": "..."},
  "split": "dev | test"
}
```

* **Gold evidence is a quote, not offsets.** `eval/gold.py` finds each quote
  in the document text (whitespace ignored) and turns it into a character
  span, so gold labels survive re-ingestion and any chunking. A quote that is
  missing or occurs more than once stops the run; add `"occurrence": n` for a
  deliberate repeat.
* `doc_id` comes from the manifest (`python scripts/audit_corpus.py`).
  It is derived from the file stem, so `x.pdf` and `x.json` share an id.
* `unanswerable` queries have `answerable: false`, empty `gold` and an empty
  reference answer.
* Splits: `python scripts/split_queries.py <file>` assigns a stratified 20/80
  dev/test split with a fixed seed and never moves an existing assignment.

## Writing a good gold quote

Quote the shortest passage that fully supports the reference answer,
copied from the cleaned JSON text (not the PDF: the cleaned text has page
numbers and line breaks in odd places). Avoid quotes that span a page-number
artifact such as "... all 15 erroneous data ...". One quote per clause; a
cross-document query has at least one quote from each document.
