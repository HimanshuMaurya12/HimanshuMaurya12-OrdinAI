"""End-to-end pipeline: retrieve, build the prompt, generate, check provenance.

``run`` returns a JSON-serialisable record with everything an evaluation or
an error analysis needs: the passages sent (ids, offsets, scores), the raw
model output, the parsed provenance, per-stage timings, token usage and the
model id the API reported.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

from . import prompts
from .config import PipelineConfig
from .generator import Generator, make_generator
from .provenance import check
from .retriever import Passage, Retriever


def approx_tokens(text: str) -> int:
    """~4 characters per token; used only for context-length reporting when the
    API's own count is not available (e.g. retrieval-only runs)."""
    return (len(text) + 3) // 4


class OrdinAIPipeline:
    def __init__(self, cfg: PipelineConfig, retriever: Optional[Retriever] = None,
                 generator: Optional[Generator] = None):
        self.cfg = cfg
        self.retriever = retriever if retriever is not None else (
            Retriever(cfg) if cfg.retrieval.mode != "none" else None)
        self.generator = generator if generator is not None else make_generator(cfg.generation)

    def build_prompt(self, query: str, passages: List[Passage]):
        g = self.cfg.generation
        if g.prompt == "provenance":
            ctx = prompts.labelled_context(passages) if passages else "(no passages)"
            return prompts.PROVENANCE_SYSTEM, prompts.user_prompt(query, ctx)
        system = prompts.STRICT_SYSTEM if g.prompt == "strict" else prompts.LEGACY_SYSTEM
        ctx = prompts.legacy_context(passages) if passages else "(none)\n"
        return system, prompts.user_prompt(query, ctx)

    def run(self, query: str, query_id: Optional[str] = None) -> Dict[str, object]:
        timings: Dict[str, float] = {}
        t0 = time.perf_counter()
        passages: List[Passage] = []
        if self.retriever is not None:
            t = time.perf_counter()
            passages = self.retriever.retrieve(query, timings)
            timings["retrieve_ms"] = (time.perf_counter() - t) * 1000

        system, user = self.build_prompt(query, passages)
        gen = self.generator.generate(system, user) if self.cfg.generation.backend != "none" else None
        if gen is not None:
            timings["generate_ms"] = gen.latency_ms
        answer = gen.text if gen else ""
        prov = None
        if gen is not None and not gen.error and self.cfg.generation.prompt == "provenance":
            prov = check(gen.text, passages, self.cfg.generation.provenance_policy)
            answer = prov.markdown
        timings["total_ms"] = (time.perf_counter() - t0) * 1000

        context_chars = sum(len(p.text) for p in passages)
        return {
            "query_id": query_id,
            "query": query,
            "system": self.cfg.name,
            "passages": [p.to_dict() for p in passages],
            "context_chars": context_chars,
            "context_tokens_approx": approx_tokens("".join(p.text for p in passages)),
            "raw_output": gen.text if gen else None,
            "answer": answer,
            "provenance": prov.to_dict() if prov else None,
            "generator_model": gen.model if gen else None,
            "usage": gen.usage if gen else {},
            "error": gen.error if gen else None,
            "timings_ms": {k: round(v, 2) for k, v in timings.items()},
        }

    @staticmethod
    def sources_dict(record: Dict[str, object]) -> Dict[str, str]:
        """v1 API shape: {source_file: passage text}, first passage per file."""
        out: Dict[str, str] = {}
        for p in record["passages"]:  # type: ignore[index]
            out.setdefault(p["source_file"], p["text"])
        return out
