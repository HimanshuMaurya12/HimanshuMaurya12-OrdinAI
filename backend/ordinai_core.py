"""OrdinAI engine used by the FastAPI backend.

Since v0.2 this is a thin wrapper over ``ordinai.pipeline.OrdinAIPipeline``.
The system it serves is chosen with the ``ORDINAI_SYSTEM`` environment
variable (a name from ``configs/systems.json``). The default, ``S1``, is the
v1 pipeline against the Qdrant Cloud collection ``ordinai_finance``, so the
API behaves as before, with two changes: generation runs at temperature 0,
and every call's timings, token usage and model id are logged.

``generate_answer`` still returns ``(answer_markdown, {source_file: text})``,
which is what ``main.py`` and the React frontend expect.
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ordinai.config import system_config  # noqa: E402
from ordinai.pipeline import OrdinAIPipeline  # noqa: E402

load_dotenv()
log = logging.getLogger("ordinai")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

NO_CONTEXT = ("I couldn't find relevant information in the regulatory database. "
              "Please try rephrasing your query.")
GENERIC_ERROR = "An error occurred while generating the report. Please check the backend logs for details."


class OrdinAIEngine:
    def __init__(self, system: Optional[str] = None):
        name = system or os.getenv("ORDINAI_SYSTEM", "S1")
        print(f"Initializing OrdinAI Core (system {name})...")
        self.cfg = system_config(name)
        self.pipeline = OrdinAIPipeline(self.cfg)

    def retrieve_context(self, query: str) -> Dict[str, str]:
        """Kept for compatibility: {source_file: passage text}."""
        try:
            passages = self.pipeline.retriever.retrieve(query) if self.pipeline.retriever else []
        except Exception as e:
            log.error("Retrieval error: %s", e)
            return {}
        out: Dict[str, str] = {}
        for p in passages:
            out.setdefault(p.source_file, p.text)
        return out

    def generate_answer(self, query: str) -> Tuple[str, Dict[str, str]]:
        try:
            record = self.pipeline.run(query)
        except Exception as e:
            log.error("Pipeline error: %s", e)
            return GENERIC_ERROR, {}

        log.info("query_log %s", json.dumps({
            "system": record["system"], "passages": [p["unit_id"] for p in record["passages"]],
            "timings_ms": record["timings_ms"], "usage": record["usage"],
            "generator_model": record["generator_model"], "error": record["error"],
        }))
        sources = OrdinAIPipeline.sources_dict(record)
        if self.cfg.retrieval.mode != "none" and not record["passages"]:
            return NO_CONTEXT, {}
        err = record.get("error")
        if err:
            low = err.lower()
            if "api_key" in low or "authentication" in low:
                return "Error: Invalid or missing Anthropic API key. Please check your .env file.", sources
            if "rate_limit" in low:
                return "Error: Rate limit exceeded. Please try again later.", sources
            if "model" in low:
                return "Error: Invalid model specified. Please check the model name.", sources
            return GENERIC_ERROR, sources
        return record["answer"], sources

    def close(self):
        r = self.pipeline.retriever
        if r is not None and r.vs is not None:
            r.vs.close()


if __name__ == "__main__":
    engine = OrdinAIEngine()
    test_query = "Summarize the Responsible Business Conduct framework for Small Finance Banks regarding Customer Service."
    answer, used_context = engine.generate_answer(test_query)
    print("\n" + "=" * 50)
    print(answer)
    engine.close()
