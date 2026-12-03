"""Score a run's generations with RAGAS (generation metrics in the draft's 5.2).

    python -m eval.ragas_eval runs/S1-v2__test__... --queries eval/queries/<set>.jsonl \
        --judge-model qwen2.5:32b-instruct --judge-base-url http://localhost:11434/v1 \
        --embed-model nomic-embed-text

Uses the RAGAS 0.4 "collections" API (``ragas.metrics.collections``):
Faithfulness, AnswerRelevancy, ContextPrecision (with reference) and
ContextRecall. The judge is any OpenAI-compatible endpoint, so an open-weight
judge served by Ollama or vLLM works; it must come from a different model
family than the generator. Temperature is not exposed by ``llm_factory`` in
every RAGAS version, so pin the judge model version and record it here.

Refusals are excluded from Faithfulness and AnswerRelevancy (they have no
claims to check) and counted separately by ``eval.run_eval``. Unanswerable
queries have no reference answer, so ContextPrecision / ContextRecall skip
them.

Writes ``ragas.jsonl`` (per query) and ``ragas_metrics.json`` (means with 95%
bootstrap CIs) into the run directory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from .gold import load_queries
from .metrics import aggregate, is_refusal


async def score_all(records, refs, args):
    from openai import AsyncOpenAI, OpenAI
    from ragas.embeddings import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (AnswerRelevancy, ContextPrecision, ContextRecall,
                                           Faithfulness)

    key = os.getenv(args.judge_api_key_env, "not-needed") if args.judge_api_key_env else "not-needed"
    llm = llm_factory(args.judge_model, client=AsyncOpenAI(base_url=args.judge_base_url, api_key=key))
    emb = embedding_factory("openai", model=args.embed_model,
                            client=OpenAI(base_url=args.embed_base_url or args.judge_base_url, api_key=key),
                            interface="modern")
    faith, relev = Faithfulness(llm=llm), AnswerRelevancy(llm=llm, embeddings=emb)
    cprec, crec = ContextPrecision(llm=llm), ContextRecall(llm=llm)

    out = []
    for r in records:
        row = {"query_id": r["query_id"], "category": r.get("category")}
        contexts = [p["text"] for p in r["passages"]] or [""]
        answer = r.get("answer") or ""
        ref = refs.get(r["query_id"])
        refused = is_refusal(r)
        row["refusal"] = refused
        try:
            if not refused and answer and r["passages"]:
                row["faithfulness"] = (await faith.ascore(user_input=r["query"], response=answer,
                                                          retrieved_contexts=contexts)).value
            if not refused and answer:
                row["answer_relevancy"] = (await relev.ascore(user_input=r["query"], response=answer)).value
            if ref and r["passages"]:
                row["context_precision"] = (await cprec.ascore(user_input=r["query"], reference=ref,
                                                               retrieved_contexts=contexts)).value
                row["context_recall"] = (await crec.ascore(user_input=r["query"], reference=ref,
                                                           retrieved_contexts=contexts)).value
        except Exception as e:  # keep going; the error is recorded per query
            row["error"] = f"{type(e).__name__}: {e}"
        out.append(row)
        print(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--queries", required=True)
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--judge-base-url", default=None, help="OpenAI-compatible base URL; omit for api.openai.com")
    ap.add_argument("--judge-api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--embed-model", required=True)
    ap.add_argument("--embed-base-url", default=None)
    args = ap.parse_args()

    run = Path(args.run_dir)
    records = [json.loads(l) for l in open(run / "records.jsonl", encoding="utf-8")]
    if all(r.get("raw_output") is None for r in records):
        raise SystemExit("This run has no generations (retrieval-only); nothing for RAGAS to score.")
    refs = {q.query_id: q.reference_answer for q in load_queries(args.queries) if q.answerable}
    rows = asyncio.run(score_all(records, refs, args))
    with open(run / "ragas.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    keys = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    summary = {"judge_model": args.judge_model, "judge_base_url": args.judge_base_url,
               "embed_model": args.embed_model, "overall": aggregate(rows, keys),
               "errors": sum(1 for r in rows if "error" in r)}
    try:
        import ragas
        summary["ragas_version"] = ragas.__version__
    except Exception:
        pass
    with open(run / "ragas_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
