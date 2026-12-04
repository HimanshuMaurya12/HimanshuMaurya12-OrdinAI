# OrdinAI – AI-Powered Regulatory Intelligence Engine

OrdinAI is an advanced AI-driven regulatory intelligence platform designed to ingest, process, embed, and retrieve financial regulatory documents (RBI, SEBI, etc.) using a knowledge graph + vector search architecture.

---

##  Features

- 📄 Automated document ingestion (PDF + HTML)
- 🧠 Parent-child semantic chunking
- 🔎 High-accuracy embedding using BGE-Large
- ☁️ Qdrant Cloud vector storage
- 🕸 Knowledge Graph visualization
- ⚡ GPU-optimized ingestion pipeline
- 🧾 AI-based compliance report generation

---

## 🏗 Architecture

Frontend: React  
Backend: FastAPI  
Vector DB: Qdrant Cloud  
Embeddings: BAAI/bge-large-en-v1.5  
Parsing: Unstructured.io  

---


## Retrieval and evaluation (v0.2)

The `ordinai/` package rebuilds the pipeline so that every component the
paper describes can be switched on and off, and adds the evaluation harness.
Each system (baseline, OrdinAI variant, ablation) is one entry in
`configs/systems.json`; IDs follow the draft "Baselines and Evaluation"
section.

| Component | Where | Switch |
|---|---|---|
| Corpus manifest, duplicate check, Qdrant audit | `ordinai/corpus.py`, `scripts/audit_corpus.py` | |
| Chunks with character offsets, doc ids, issuer, date | `ordinai/chunking.py`, `ordinai/index.py` | `chunking.strategy` |
| OCR for scanned PDFs at ingestion | `add_new_doc.py` | `ORDINAI_PARSE_STRATEGY` |
| Section-aware parents (numbered legal sections) | `ordinai/sections.py` | `chunking.strategy = "section"` |
| BM25 and hybrid BM25 + dense (RRF) | `ordinai/bm25.py`, `ordinai/retriever.py` | `retrieval.mode` |
| Cross-encoder reranker | `ordinai/rerank.py` | `retrieval.reranker` |
| Parent expansion, dedupe by file (v1 rules) | `ordinai/retriever.py` | `retrieval.parent_expansion`, `retrieval.dedupe_by_file` |
| Sentence-level citations, provenance check, strict refusal | `ordinai/provenance.py`, `ordinai/prompts.py` | `generation.prompt = "provenance"` |
| Strict refusal prompt (ablation A7) | `ordinai/prompts.py` | `generation.prompt = "strict"` |
| Timings, token usage, model id per call | `ordinai/generator.py`, `ordinai/pipeline.py` | always on |
| Temperature (off by default; see below) | `ordinai/generator.py` | `generation.temperature` |
| Open-weight generator (vLLM, Ollama, llama.cpp, TGI) | `ordinai/generator.py` | `generation.backend = "openai_compatible"` |
| Retrieval metrics, bootstrap CIs, paired tests | `eval/metrics.py`, `eval/run_eval.py`, `eval/compare.py` | |
| RAGAS (any OpenAI-compatible judge) | `eval/ragas_eval.py` | |
| Blinded human-eval sheets, kappa, judge check | `eval/human_eval.py` | |
| Query set schema and a draft set | `eval/queries/` | |

The FastAPI backend now runs on this package. `ORDINAI_SYSTEM` picks the
system it serves; the default `S1` reads the existing Qdrant Cloud collection
`ordinai_finance` exactly as before, and also logs each call's timings,
tokens and model id.

**Temperature.** v1 sends no temperature, and neither does any system here by
default. The draft evaluation section asks for temperature 0. That works on
`claude-sonnet-4-6` only with `anthropic<2`: SDK 2.x sends API version
2026-10-21, which rejects `temperature` on every model, and the code then
stops with an error rather than silently sampling at the default. To run at
temperature 0, install `anthropic>=1,<2` and add
`--set generation.temperature=0`; otherwise report 3 runs (mean and SD), as
the draft's reproducibility table already allows.

### Systems

| ID | What it is | Needs its own index |
|---|---|---|
| `S1` | v1 as deployed, Qdrant Cloud `ordinai_finance` (read-only) | no |
| `S1-v2` | v1 settings re-indexed with offsets (reference for everything below) | yes |
| `B0` | closed book: same prompt, no context | no |
| `B1`, `B1-matched` | flat 512-token chunks, dense top 5 / context-matched k | yes (`v2_flat`) |
| `B2` | BM25 over B1's chunks | uses `v2_flat` |
| `B3` | child-only (= ablation A1 off) | uses `v2_char` |
| `A2`, `A5-k3`, `A5-k10`, `A7` | dedupe off, top-k 3 / 10, strict refusal | use `v2_char` |
| `A3-*`, `A4-*`, `A6-minilm` | parent size, child size, embedding model | yes, one each |
| `S2` | hybrid BM25 + dense, RRF | uses `v2_char` |
| `S3` | S2 + `BAAI/bge-reranker-base` over 50 candidates | uses `v2_char` |
| `S3-sec` | S3 with section-aware parents | yes (`v2_section`) |
| `*-prov` | the same system with JSON citations checked by the provenance parser | as its base |
| `smoke` | hash embedder, in-memory store, no LLM: offline tests only, numbers meaningless | yes |

S4 (fine-tuned open-weight generator) is not built.

## Reproducing results

All commands run from the repository root.

```bash
pip install -r requirements.txt            # + requirements-eval.txt for RAGAS
export PYTHONPATH=$PWD
CORPUS=/path/to/OrdinAI_Cleaned_JSONs      # the Drive folder, synced locally
```

1. **Audit the corpus** (step 1). Writes `data/manifest.csv` and
   `data/audit.json` (documents per issuer, exact-duplicate groups; with
   Qdrant credentials in `.env`, the v1 collection's point count and files
   missing from either side).

   ```bash
   python scripts/audit_corpus.py --corpus $CORPUS --qdrant-collection ordinai_finance
   ```

2. **Build the indexes** (step 2). Each builds chunks with offsets, a BM25
   index and child embeddings into a local embedded Qdrant under `indexes/`,
   so the cloud collection is never touched. bge-large on CPU is slow for the
   full corpus; use a GPU host and `--set embedding.device=cuda`.

   ```bash
   python -m ordinai.index --corpus $CORPUS --system S1-v2
   python -m ordinai.index --corpus $CORPUS --system B1
   python -m ordinai.index --corpus $CORPUS --system S3-sec
   ```

3. **Prepare the query set** (step 5): see `eval/queries/README.md`. Assign
   splits with `python scripts/split_queries.py <file>`.

4. **Run retrieval for every system** (free, no API calls):

   ```bash
   for s in S1-v2 B1 B2 B3 A2 S2 S3 S3-sec; do
     python -m eval.run_eval --system $s --queries eval/queries/<set>.jsonl \
       --corpus $CORPUS --split test --set generation.backend=none
   done
   python -m eval.compare runs/S2__test__* runs/S1-v2__test__*
   ```

   Pick B1-matched's k on the dev split with `scripts/match_context.py`.

5. **Run generation** (costs API calls) by dropping the `--set` above, then
   score with RAGAS using a judge from a different model family:

   ```bash
   python -m eval.ragas_eval runs/S1-v2__test__... --queries eval/queries/<set>.jsonl \
     --judge-model <model> --judge-base-url <openai-compatible URL> --embed-model <model>
   ```

6. **Human evaluation**: `python -m eval.human_eval export ...`, then
   `python -m eval.human_eval agree sheet_A.csv sheet_B.csv --key key.csv --ragas runs/...`.

7. **Freeze**: `pip freeze > requirements.lock.txt`, tag the commit, and keep
   `runs/<run>/config.json` and `records.jsonl` with the paper's tables.

Each run directory holds the resolved config, every retrieved passage with
offsets and scores, raw model output, timings, token usage and the model id
the API reported.

## Tests

```bash
python -m unittest discover -s tests -v
```

The 32 tests use only the standard library and a synthetic corpus in
`tests/fixtures/corpus`, so they run without models, Qdrant or API keys.
