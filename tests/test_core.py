"""Unit and end-to-end tests. Standard library only (unittest), so they run
without the model, vector-database or API dependencies:

    python -m unittest discover -s tests -v      (or: pytest tests)

The end-to-end tests use the synthetic corpus in tests/fixtures/corpus, a
hashing embedder, the in-memory vector store and a scripted generator.
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.gold import Query, find_quote, resolve_spans  # noqa: E402
from eval.metrics import (bootstrap_ci, covered, is_relevant, mcnemar, paired_bootstrap,  # noqa: E402
                          retrieval_metrics)
from ordinai.bm25 import BM25Index, rrf_fuse, tokenize  # noqa: E402
from ordinai.chunking import _PortedRecursiveSplitter, chunk_document, locate  # noqa: E402
from ordinai.config import ChunkingConfig, build_config, parse_override, system_config  # noqa: E402
from ordinai.corpus import infer_issue_date, infer_issuer, load_corpus, make_doc_id  # noqa: E402
from ordinai.generator import Generation, Generator  # noqa: E402
from ordinai.index import build_index  # noqa: E402
from ordinai.pipeline import OrdinAIPipeline  # noqa: E402
from ordinai.provenance import check  # noqa: E402
from ordinai.retriever import Passage, Retriever  # noqa: E402
from ordinai.sections import split_sections  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "corpus"


class TestCorpus(unittest.TestCase):
    def test_doc_id_is_stable_across_extensions(self):
        self.assertEqual(make_doc_id("abc def.pdf"), make_doc_id("abc def.json"))
        self.assertNotEqual(make_doc_id("a.json"), make_doc_id("b.json"))

    def test_issuer_and_date(self):
        self.assertEqual(infer_issuer("RBI_Master_Directions_x.json", ""), "RBI")
        self.assertEqual(infer_issuer("x.json", "SECURITIES AND EXCHANGE BOARD OF INDIA"), "SEBI")
        self.assertEqual(infer_issuer("x.json", "Our revenue grew"), "UNKNOWN")
        self.assertEqual(infer_issuer("SEBI_Circulars_x.json", ""), "SEBI")
        self.assertEqual(infer_issue_date("RBI/2025-26/141 September 15, 2025"), "2025-09-15")
        self.assertEqual(infer_issue_date("dated 6th January, 2025"), "2025-01-06")

    def test_load_fixture_corpus(self):
        docs = load_corpus(str(FIXTURES))
        self.assertEqual(len(docs), 3)
        ar = [d for d in docs.values() if "Annual" in d.source_file][0]
        self.assertFalse(ar.is_regulatory)


class TestChunking(unittest.TestCase):
    TEXT = ("Para one has words.\n\n" * 30) + ("A long line without breaks " * 40) + "\nEnd."

    def test_offsets_point_at_text(self):
        cfg = ChunkingConfig(parent_chars=300, parent_overlap=30, child_chars=80, child_overlap=10)
        parents, children = chunk_document("d", "d.json", self.TEXT, cfg)
        self.assertTrue(parents and children)
        for c in parents + children:
            self.assertEqual(self.TEXT[c.start:c.end], c.text)
            self.assertLessEqual(len(c.text), 300 if c.level == "parent" else 80)
        for c in children:
            p = next(p for p in parents if p.chunk_id == c.parent_id)
            self.assertTrue(p.start <= c.start and c.end <= p.end)

    def test_ported_splitter_matches_langchain_when_installed(self):
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except ImportError:
            self.skipTest("langchain_text_splitters not installed")
        with open(FIXTURES / "RBI_Sample_Payment_Rules.json", encoding="utf-8") as f:
            text = json.load(f)[0]["text"] * 3
        for size, ov in [(2000, 200), (400, 50), (120, 20)]:
            ours = _PortedRecursiveSplitter(size, ov).split_text(text)
            theirs = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=ov).split_text(text)
            self.assertEqual(ours, theirs)

    def test_flat_strategy_has_one_level(self):
        cfg = ChunkingConfig(strategy="flat", flat_chars=200, flat_overlap=20)
        parents, children = chunk_document("d", "d.json", self.TEXT, cfg)
        self.assertIs(parents, children)

    def test_locate_handles_repeats(self):
        text = "abc abc abc abc"
        self.assertEqual(locate(text, ["abc abc", "abc abc"], 0), [(0, 7), (8, 15)])


class TestSections(unittest.TestCase):
    def setUp(self):
        with open(FIXTURES / "RBI_Sample_Payment_Rules.json", encoding="utf-8") as f:
            self.text = json.load(f)[0]["text"]

    def test_skips_cover_letter_and_contents(self):
        secs = split_sections(self.text, min_chars=50)
        labels = [s.label for s in secs]
        self.assertEqual(labels[0], "Preamble")
        self.assertTrue(labels[1].startswith("1. Short Title"))
        self.assertIn("2. Capital Requirements", labels)
        self.assertTrue(labels[-1].startswith("4. Escrow"))
        # the contents entries "1." / "2." before the body are not sections
        self.assertGreater(secs[1].start, self.text.index("Table of Contents"))

    def test_sections_cover_text(self):
        secs = split_sections(self.text, min_chars=50)
        self.assertEqual(secs[0].start, 0)
        self.assertEqual(secs[-1].end, len(self.text))
        for a, b in zip(secs, secs[1:]):
            self.assertEqual(a.end, b.start)

    def test_no_numbering_falls_back(self):
        self.assertEqual(split_sections("plain text with no numbered headings"), [])

    def test_section_chunking_labels_parents(self):
        cfg = ChunkingConfig(strategy="section", min_section_chars=50, max_section_chars=4000)
        parents, children = chunk_document("d", "d.json", self.text, cfg)
        self.assertTrue(any(p.section and p.section.startswith("2. Capital") for p in parents))
        for c in parents + children:
            self.assertEqual(self.text[c.start:c.end], c.text)


class TestBM25(unittest.TestCase):
    def test_ranking_and_identifiers(self):
        idx = BM25Index().build([
            ("a", "net worth of Rs 15 crore for authorisation"),
            ("b", "escrow account core portion no loan"),
            ("c", "circular DPSS.CO.PD.No.1810/02.14.008/2019-20 on payment aggregators"),
        ])
        self.assertEqual(idx.search("minimum net worth", 1)[0][0], "a")
        self.assertEqual(idx.search("DPSS.CO.PD.No.1810/02.14.008/2019-20", 1)[0][0], "c")
        self.assertIn("dpss.co.pd.no.1810/02.14.008/2019-20", tokenize("see DPSS.CO.PD.No.1810/02.14.008/2019-20"))

    def test_save_load_roundtrip(self):
        idx = BM25Index().build([("a", "alpha beta"), ("b", "beta gamma")])
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "bm25.json.gz")
            idx.save(p)
            self.assertEqual(BM25Index.load(p).search("gamma", 2), idx.search("gamma", 2))

    def test_rrf(self):
        fused = rrf_fuse([["a", "b", "c"], ["c", "a"]], k=60)
        self.assertEqual([c for c, _ in fused][:2], ["a", "c"])


class TestMetrics(unittest.TestCase):
    def test_relevance_uses_shorter_length(self):
        self.assertTrue(is_relevant(("d", 0, 400), ("d", 100, 2000)))   # child inside long gold
        self.assertFalse(is_relevant(("d", 0, 400), ("d", 100, 2000), mode="span"))
        self.assertFalse(is_relevant(("x", 0, 400), ("d", 0, 400)))

    def test_retrieval_metrics(self):
        gold = [("d", 1000, 1200), ("d", 5000, 5100)]
        passages = [("e", 0, 500), ("d", 900, 1300), ("d", 4000, 6000)]
        m = retrieval_metrics(passages, gold)
        self.assertEqual(m["hit@1"], 0.0)
        self.assertEqual(m["hit@3"], 1.0)
        self.assertEqual(m["recall@5"], 1.0)
        self.assertAlmostEqual(m["mrr@10"], 0.5)
        self.assertTrue(0 < m["ndcg@10"] <= 1)

    def test_covered_merges_intervals(self):
        self.assertAlmostEqual(covered(("d", 0, 100), [("d", 0, 60), ("d", 50, 100)]), 1.0)

    def test_bootstrap_and_tests(self):
        mean, lo, hi = bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1])
        self.assertTrue(lo <= mean <= hi)
        res = paired_bootstrap([1, 1, 1, 0], [0, 1, 0, 0])
        self.assertGreater(res["mean_diff"], 0)
        self.assertEqual(mcnemar([1, 1, 0], [1, 1, 0])["p_value"], 1.0)


class TestGold(unittest.TestCase):
    def test_find_quote_ignores_whitespace(self):
        text = "No loan is\n\npermissible against the core portion."
        hits = find_quote(text, "No loan is permissible against")
        self.assertEqual(len(hits), 1)
        s, e = hits[0]
        self.assertTrue(text[s:e].startswith("No loan"))
        self.assertTrue(text[s:e].endswith("against"))

    def test_resolve_reports_missing_quote(self):
        docs = load_corpus(str(FIXTURES))
        doc_id = make_doc_id("RBI_Sample_Payment_Rules.json")
        q = Query("q1", "?", "single_document", True, "easy",
                  [{"doc_id": doc_id, "quote": "this sentence is not there"}], "", {"status": "reviewed"})
        self.assertTrue(resolve_spans([q], docs))


class TestProvenance(unittest.TestCase):
    P = [Passage(1, "P1", "p1", "u1", "d", "rules.json", "A PA needs a net worth of Rs 15 crore.", 0, 10,
                 "2. Capital", 1.0),
         Passage(2, "P2", "p2", "u2", "d", "rules.json", "No loan against the core portion.", 20, 40, None, 0.9)]

    def test_valid_answer_renders_sources(self):
        out = json.dumps({"answer_type": "answer", "sentences": [
            {"text": "The minimum net worth is Rs 15 crore.", "citations": ["P1"]}]})
        r = check(out, self.P)
        self.assertEqual(r.status, "answer")
        self.assertIn("[Source: rules.json, 2. Capital]", r.markdown)

    def test_strict_withholds_on_bad_citation(self):
        out = "```json\n" + json.dumps({"answer_type": "answer", "sentences": [
            {"text": "Net worth is Rs 15 crore.", "citations": ["P1"]},
            {"text": "Loans are allowed.", "citations": ["P7"]}]}) + "\n```"
        self.assertEqual(check(out, self.P, "strict").status, "refusal")
        lenient = check(out, self.P, "lenient")
        self.assertEqual(lenient.status, "answer")
        self.assertEqual(len(lenient.dropped), 1)

    def test_uncited_and_garbage(self):
        out = json.dumps({"answer_type": "answer", "sentences": [{"text": "x", "citations": []}]})
        self.assertEqual(check(out, self.P).status, "refusal")
        self.assertEqual(check("not json at all", self.P).status, "refusal")
        self.assertEqual(check('{"answer_type": "refusal", "sentences": []}', self.P).status, "refusal")


class TestConfig(unittest.TestCase):
    def test_systems_resolve(self):
        from ordinai.config import load_systems
        for name in load_systems():
            system_config(name)  # raises on unknown keys or bad values
        s3 = system_config("S3")
        self.assertEqual(s3.retrieval.mode, "hybrid")
        self.assertTrue(s3.retrieval.reranker)
        self.assertEqual(system_config("S1").index.collection, "ordinai_finance")
        self.assertIsNone(system_config("S1").generation.temperature)
        self.assertTrue(os.path.isabs(system_config("S1-v2").index.qdrant_path))

    def test_temperature_by_sdk_version(self):
        from ordinai.generator import anthropic_temperature_kwargs

        def old_create(model, max_tokens, messages, temperature=None): ...
        def new_create(model, max_tokens, messages): ...
        self.assertEqual(anthropic_temperature_kwargs("2.17.0", new_create, None), {})
        self.assertEqual(anthropic_temperature_kwargs("0.40.0", old_create, 0.0), {"temperature": 0.0})
        self.assertEqual(anthropic_temperature_kwargs("1.3.0", new_create, 0.0),
                         {"extra_body": {"temperature": 0.0}})
        with self.assertRaises(ValueError):
            anthropic_temperature_kwargs("2.17.0", new_create, 0.0)

    def test_override_and_validation(self):
        self.assertEqual(parse_override("retrieval.top_k=10"), {"retrieval": {"top_k": 10}})
        with self.assertRaises(ValueError):
            build_config({"retrieval": {"mode": "magic"}})
        with self.assertRaises(KeyError):
            build_config({"retrieval": {"nope": 1}})


class ScriptedGenerator(Generator):
    def __init__(self, text):
        self.text = text
        self.calls = []

    def generate(self, system, user):
        self.calls.append((system, user))
        return Generation(text=self.text, model="scripted", usage={"input_tokens": 1, "output_tokens": 1})


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.overrides = {"embedding": {"model": "hash-256"},
                         "index": {"backend": "memory", "local_dir": cls.tmp.name},
                         "chunking": {"parent_chars": 400, "parent_overlap": 40,
                                      "child_chars": 120, "child_overlap": 20},
                         "generation": {"backend": "none"}}
        build_index(build_config(cls.overrides), str(FIXTURES))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _cfg(self, **retrieval):
        o = json.loads(json.dumps(self.overrides))
        o["retrieval"] = retrieval
        return build_config(o)

    def test_modes_return_offsets(self):
        docs = load_corpus(str(FIXTURES))
        for mode in ("dense", "bm25", "hybrid"):
            r = Retriever(self._cfg(mode=mode))
            ps = r.retrieve("minimum net worth for authorisation")
            self.assertTrue(ps, mode)
            for p in ps:
                self.assertEqual(docs[p.doc_id].text[p.start:p.end], p.text)

    def test_v1_dedupe_keeps_one_parent_per_file(self):
        ps = Retriever(self._cfg(mode="bm25", top_k=6)).retrieve("sample entity net worth escrow complaints")
        self.assertEqual(len({p.source_file for p in ps}), len(ps))

    def test_dedupe_off_fills_k_distinct_parents(self):
        ps = Retriever(self._cfg(mode="bm25", top_k=3, dedupe_by_file=False)).retrieve(
            "sample entity net worth escrow complaints")
        self.assertEqual(len(ps), 3)
        self.assertEqual(len({p.passage_id for p in ps}), 3)

    def test_child_only(self):
        ps = Retriever(self._cfg(mode="bm25", parent_expansion=False)).retrieve("core portion loan")
        self.assertTrue(all(len(p.text) <= 120 for p in ps))

    def test_reranker_hook(self):
        from ordinai.rerank import LexicalOverlapReranker
        cfg = self._cfg(mode="hybrid", reranker="lexical")
        r = Retriever(cfg, reranker=LexicalOverlapReranker())
        ps = r.retrieve("core portion loan lien")
        self.assertIn("rerank", ps[0].scores)

    def test_pipeline_provenance_and_closed_book(self):
        cfg = self._cfg(mode="bm25")
        cfg.generation.backend = "anthropic"  # any non-"none" value; generator is injected
        cfg.generation.prompt = "provenance"
        gen = ScriptedGenerator(json.dumps({"answer_type": "answer", "sentences": [
            {"text": "No loan is permissible against the core portion.", "citations": ["P1"]}]}))
        rec = OrdinAIPipeline(cfg, generator=gen).run("Can a loan be taken against the core portion?", "q1")
        self.assertEqual(rec["provenance"]["status"], "answer")
        self.assertIn("[P1]", gen.calls[0][1])
        self.assertIn("generate_ms", rec["timings_ms"])

        cb = self._cfg(mode="none")
        cb.generation.backend = "anthropic"
        gen2 = ScriptedGenerator("I cannot find this in the current database.")
        rec2 = OrdinAIPipeline(cb, retriever=None, generator=gen2).run("anything")
        self.assertEqual(rec2["passages"], [])
        self.assertIn("(none)", gen2.calls[0][1])


if __name__ == "__main__":
    unittest.main()
