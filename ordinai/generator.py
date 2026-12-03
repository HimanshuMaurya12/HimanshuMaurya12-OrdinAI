"""Generator back ends. All record token usage, the model id the API reports
and wall-clock time, which v1 did not (build plan step 3).

* ``anthropic``          the v1 generator (Claude via the Anthropic API)
* ``openai_compatible``  any OpenAI-style /v1/chat/completions server, which is
                         how open-weight models are usually served (vLLM,
                         Ollama, llama.cpp server, TGI). Uses only the
                         standard library, no extra dependency.
* ``none``               retrieval-only runs (retrieval metrics need no LLM)
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, Optional

from .config import GenerationConfig


@dataclass
class Generation:
    text: str
    model: Optional[str] = None          # model id reported by the API
    usage: Dict[str, int] = field(default_factory=dict)
    latency_ms: float = 0.0
    error: Optional[str] = None


class Generator:
    def generate(self, system: str, user: str) -> Generation:
        raise NotImplementedError


class NullGenerator(Generator):
    def generate(self, system: str, user: str) -> Generation:
        return Generation(text="", model=None)


class AnthropicGenerator(Generator):
    def __init__(self, cfg: GenerationConfig):
        import anthropic

        self.cfg = cfg
        self.client = anthropic.Anthropic(api_key=os.getenv(cfg.api_key_env))

    def generate(self, system: str, user: str) -> Generation:
        t = time.perf_counter()
        try:
            resp = self.client.messages.create(
                model=self.cfg.model, max_tokens=self.cfg.max_tokens,
                temperature=self.cfg.temperature, system=system,
                messages=[{"role": "user", "content": user}],
            )
        except Exception as e:  # surfaced in the run record, never swallowed silently
            return Generation(text="", model=self.cfg.model, error=f"{type(e).__name__}: {e}",
                              latency_ms=(time.perf_counter() - t) * 1000)
        text = "".join(getattr(b, "text", "") for b in resp.content)
        u = resp.usage
        usage = {"input_tokens": getattr(u, "input_tokens", 0) or 0,
                 "output_tokens": getattr(u, "output_tokens", 0) or 0}
        return Generation(text=text, model=getattr(resp, "model", self.cfg.model), usage=usage,
                          latency_ms=(time.perf_counter() - t) * 1000)


class OpenAICompatibleGenerator(Generator):
    def __init__(self, cfg: GenerationConfig, timeout: float = 300.0):
        if not cfg.base_url:
            raise ValueError("generation.base_url is required for openai_compatible, "
                             "e.g. http://localhost:11434/v1 for Ollama")
        self.cfg = cfg
        self.timeout = timeout
        self.api_key = os.getenv(cfg.api_key_env, "") if cfg.api_key_env else ""

    def generate(self, system: str, user: str) -> Generation:
        body = {
            "model": self.cfg.model, "max_tokens": self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        req = urllib.request.Request(
            self.cfg.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})},
        )
        t = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
        except Exception as e:
            return Generation(text="", model=self.cfg.model, error=f"{type(e).__name__}: {e}",
                              latency_ms=(time.perf_counter() - t) * 1000)
        text = data["choices"][0]["message"].get("content") or ""
        u = data.get("usage") or {}
        usage = {"input_tokens": int(u.get("prompt_tokens", 0) or 0),
                 "output_tokens": int(u.get("completion_tokens", 0) or 0)}
        return Generation(text=text, model=data.get("model", self.cfg.model), usage=usage,
                          latency_ms=(time.perf_counter() - t) * 1000)


def make_generator(cfg: GenerationConfig) -> Generator:
    if cfg.backend == "none":
        return NullGenerator()
    if cfg.backend == "anthropic":
        return AnthropicGenerator(cfg)
    return OpenAICompatibleGenerator(cfg)
