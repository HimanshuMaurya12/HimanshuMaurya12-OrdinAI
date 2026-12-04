"""Configuration for indexing, retrieval and generation.

One ``PipelineConfig`` describes a complete system (a baseline, OrdinAI-v1, or
an ablation). Named systems live in ``configs/systems.json``; each entry is a
set of overrides applied on top of the defaults below, so a system file only
lists what differs.

Defaults reproduce OrdinAI-v1 as built at commit 8b04e5d (dense parent-child
retrieval, top 6 children, first parent per source file, Claude generator),
except that every call's timings, token usage and model id are recorded.
Temperature is not sent by default; see ``GenerationConfig.temperature``.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ChunkingConfig:
    # "char"    = OrdinAI-v1: recursive character splitter for parents and children
    # "section" = parents follow numbered legal sections (build plan step 10),
    #             falling back to "char" when a document has no usable numbering
    # "flat"    = single-level chunks (baseline B1/B2); children == parents
    strategy: str = "char"
    parent_chars: int = 2000
    parent_overlap: int = 200
    child_chars: int = 400
    child_overlap: int = 50
    # "section" strategy only: sections longer than this are split with the
    # character splitter; shorter than min_section_chars are merged forward.
    max_section_chars: int = 4000
    min_section_chars: int = 200
    # "flat" strategy: B1 uses 512 tokens with 10% overlap; at ~4 chars/token.
    flat_chars: int = 2048
    flat_overlap: int = 205


@dataclass
class IndexConfig:
    # "qdrant" (Qdrant Cloud or a local Qdrant path) or "memory" (numpy, tests
    # and small corpora). The v1 collection is "ordinai_finance".
    backend: str = "qdrant"
    collection: str = "ordinai_finance"
    # Local index directory: chunk store, BM25 index, memory vectors.
    local_dir: str = "indexes/default"
    # Set to a filesystem path to use embedded Qdrant (no server needed).
    qdrant_path: Optional[str] = None
    # True for the v1 cloud collection, whose payload has no offsets or doc ids.
    legacy_payload: bool = False


@dataclass
class EmbeddingConfig:
    model: str = "BAAI/bge-large-en-v1.5"
    device: str = "cpu"
    # v1 encodes queries without bge's retrieval instruction; kept for parity.
    query_instruction: str = ""
    normalize: bool = True
    batch_size: int = 32


@dataclass
class RetrievalConfig:
    # "dense" (v1), "bm25" (B2), "hybrid" (dense + BM25 fused with RRF, step 8)
    # or "none" (closed-book B0)
    mode: str = "dense"
    top_k: int = 6
    # Candidates pulled from each retriever before fusion / reranking.
    candidate_k: int = 50
    rrf_k: int = 60
    # Return the parent of each hit (v1) or the child itself (B3 / ablation A1).
    parent_expansion: bool = True
    # v1 keeps only the first parent per source file (ablation A2).
    dedupe_by_file: bool = True
    # When dedupe_by_file is False, still drop exact duplicate parents.
    dedupe_parents: bool = True
    # Cross-encoder reranker (step 9). None = off.
    reranker: Optional[str] = None
    rerank_candidates: int = 50
    reranker_device: str = "cpu"


@dataclass
class GenerationConfig:
    # "anthropic" (v1), "openai_compatible" (any open-weight model served by
    # vLLM, Ollama, llama.cpp server, TGI ...), or "none" (retrieval only).
    backend: str = "anthropic"
    model: str = "claude-sonnet-4-6"
    base_url: Optional[str] = None  # openai_compatible only
    api_key_env: str = "ANTHROPIC_API_KEY"
    max_tokens: int = 1500
    # None = send no temperature (v1 behaviour). 0.0 makes runs near-deterministic
    # on claude-sonnet-4-6, but only with anthropic<2: SDK 2.x sends API version
    # 2026-10-21, which rejects temperature on every model (see README).
    temperature: Optional[float] = None
    # "legacy" = v1 prompt (summarise closest regulation when unsure);
    # "strict" = refuse unless a passage answers the question (ablation A7);
    # "provenance" = strict + sentence-level JSON citations (step 7).
    prompt: str = "legacy"
    # Provenance mode: "strict" turns any uncited or wrongly cited answer into
    # a structured refusal; "lenient" drops the offending sentences and flags.
    provenance_policy: str = "strict"


@dataclass
class PipelineConfig:
    name: str = "S1"
    description: str = "OrdinAI-v1 as implemented"
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _apply(obj: Any, overrides: Dict[str, Any], path: str = "") -> None:
    valid = {f.name: f for f in fields(obj)}
    for key, value in overrides.items():
        if key not in valid:
            raise KeyError(f"Unknown config key '{path}{key}'")
        current = getattr(obj, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise TypeError(f"'{path}{key}' expects an object")
            _apply(current, value, f"{path}{key}.")
        else:
            setattr(obj, key, value)


def build_config(overrides: Optional[Dict[str, Any]] = None) -> PipelineConfig:
    cfg = PipelineConfig()
    if overrides:
        _apply(cfg, copy.deepcopy(overrides))
    _validate(cfg)
    # Relative index paths are relative to the repository, not the working
    # directory, so the backend (run from backend/) and the CLIs agree.
    for attr in ("local_dir", "qdrant_path"):
        p = getattr(cfg.index, attr)
        if p and not os.path.isabs(p):
            setattr(cfg.index, attr, str(REPO_ROOT / p))
    return cfg


def _validate(cfg: PipelineConfig) -> None:
    choices = {
        "chunking.strategy": (cfg.chunking.strategy, {"char", "section", "flat"}),
        "index.backend": (cfg.index.backend, {"qdrant", "memory"}),
        "retrieval.mode": (cfg.retrieval.mode, {"dense", "bm25", "hybrid", "none"}),
        "generation.backend": (cfg.generation.backend, {"anthropic", "openai_compatible", "none"}),
        "generation.prompt": (cfg.generation.prompt, {"legacy", "strict", "provenance"}),
        "generation.provenance_policy": (cfg.generation.provenance_policy, {"strict", "lenient"}),
    }
    for key, (value, allowed) in choices.items():
        if value not in allowed:
            raise ValueError(f"{key}={value!r}; expected one of {sorted(allowed)}")
    if cfg.retrieval.top_k < 1 and cfg.retrieval.mode != "none":
        raise ValueError("retrieval.top_k must be >= 1")


def load_systems(path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    path = path or os.environ.get("ORDINAI_SYSTEMS", str(REPO_ROOT / "configs" / "systems.json"))
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {k: v for k, v in data.items() if not k.startswith("_")}


def deep_merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def system_config(name: str, extra: Optional[Dict[str, Any]] = None,
                  systems_path: Optional[str] = None) -> PipelineConfig:
    """Resolve a named system (with ``extends`` chains) plus ad-hoc overrides."""
    systems = load_systems(systems_path)
    if name not in systems:
        raise KeyError(f"Unknown system '{name}'. Known: {', '.join(sorted(systems))}")
    chain = []
    seen = set()
    cur: Optional[str] = name
    while cur:
        if cur in seen:
            raise ValueError(f"Cycle in 'extends' at {cur}")
        seen.add(cur)
        entry = systems[cur]
        chain.append(entry)
        cur = entry.get("extends")
    merged: Dict[str, Any] = {}
    for entry in reversed(chain):
        body = {k: v for k, v in entry.items() if k != "extends"}
        merged = deep_merge(merged, body)
    merged["name"] = name
    if extra:
        merged = deep_merge(merged, extra)
    return build_config(merged)


def parse_override(expr: str) -> Dict[str, Any]:
    """Turn ``retrieval.top_k=10`` into ``{"retrieval": {"top_k": 10}}``."""
    if "=" not in expr:
        raise ValueError(f"Override must look like key.sub=value, got {expr!r}")
    key, raw = expr.split("=", 1)
    try:
        value: Any = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    out: Dict[str, Any] = {}
    cur = out
    parts = key.split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value
    return out
