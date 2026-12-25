import unittest
from unittest.mock import Mock

import pandas as pd

from scripts.hw3_metrics import evaluate_rankings
from scripts.hw3_rankers import CatalogFeatures
from scripts.rag_demo import MAX_EXCERPT_CHARS, ROOT, RagDemo
from scripts.run_hw3 import load_inputs

EXAMPLE = "Чем измерить TCP и UDP пропускную способность сети?"
UNKNOWN = "Как перевести шумерскую клинопись?"


class RagDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.small = RagDemo(catalog_size=18)
        cls.expanded = RagDemo()

    def test_expanded_demo_returns_verified_source_excerpts(self):
        response = self.expanded.answer(EXAMPLE)
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["generation_state"], "not_requested")
        self.assertIn("iperf3", {item["tool_id"] for item in response["recommendations"]})
        self.assertLessEqual(len(response["recommendations"]), 3)
        sources = {source["source_id"]: source for source in response["sources"]}
        for item in response["recommendations"]:
            source = sources[item["source_ids"][0]]
            document = self.expanded.sources[source["tool_id"]]
            lines = document.content.splitlines()
            quoted_range = "\n".join(lines[source["line_start"] - 1 : source["line_end"]])
            self.assertTrue(quoted_range.startswith(source["text"]))
            self.assertLessEqual(len(source["text"]), MAX_EXCERPT_CHARS)
            self.assertEqual(item["reason"], source["text"])
            self.assertEqual(item["source_url"], document.source_url)
        self.assertEqual(response, self.expanded.answer(EXAMPLE))

    def test_refusal_precedes_generation_in_both_catalogs(self):
        generator = Mock()
        for demo in (self.small, self.expanded):
            with self.subTest(catalog=demo.catalog_size):
                result = demo.answer(UNKNOWN, generator)
                self.assertEqual(result["status"], "no_answer")
                self.assertEqual(result["generation_state"], "no_context")
                self.assertFalse(result["generation_used"])
                self.assertEqual(result["sources"], [])
        self.assertEqual(self.small.context(UNKNOWN, all_catalog=True)["sources"], [])
        generator.generate.assert_not_called()

    def test_full_context_only_expands_the_retrieved_context(self):
        narrow = self.small.context(EXAMPLE)
        broad = self.small.context(EXAMPLE, all_catalog=True)
        self.assertEqual(broad["sources"][: len(narrow["sources"])], narrow["sources"])
        self.assertEqual(len({source["tool_id"] for source in broad["sources"]}), 18)
        self.assertEqual(broad["retrieved_tool_ids"], narrow["retrieved_tool_ids"])
        self.assertEqual(
            self.small.answer(EXAMPLE, all_catalog=True)["recommendations"],
            self.small.answer(EXAMPLE)["recommendations"],
        )
        with self.assertRaises(ValueError):
            self.expanded.context(EXAMPLE, all_catalog=True)

    def test_same_retrieved_tools_as_the_frozen_served_benchmark(self):
        tools, queries, labels = load_inputs(ROOT)
        test = queries.loc[queries.split.eq("test")]
        features = CatalogFeatures(tools).transform(test)
        small_results, _ = evaluate_rankings(
            features.merge(test, on="query_id").merge(labels, on=["query_id", "tool_id"]),
            score_col="bm25_ru",
            support_col="bm25_ru",
            threshold=self.small.threshold,
            apply_gate=True,
        )
        expanded_results = pd.read_csv(
            ROOT / "reports/hw3_100/served_queries.csv", keep_default_na=False
        )
        for demo, source in (
            (self.small, small_results.merge(test, on=["query_id", "family_id", "split"])),
            (
                self.expanded,
                expanded_results.loc[
                    expanded_results.model.eq("bm25_ru") & expanded_results.split.eq("test")
                ],
            ),
        ):
            self.assertFalse(source.empty)
            for row in source.itertuples(index=False):
                with self.subTest(catalog=demo.catalog_size, query=row.query_id):
                    context = demo.context(row.query_text)
                    self.assertEqual(
                        context["retrieved_tool_ids"], row.top3.split("|") if row.top3 else []
                    )

    def test_generated_recommendation_uses_trusted_metadata(self):
        context = self.small.context(EXAMPLE)
        source = context["sources"][0]
        generator = Mock()
        generator.generate.return_value = {
            "status": "ok",
            "recommendations": [
                {
                    "tool_id": source["tool_id"],
                    "reason": "Утилита измеряет пропускную способность.",
                    "source_ids": [source["source_id"]],
                }
            ],
        }
        response = self.small.answer(EXAMPLE, generator)
        self.assertTrue(response["generation_used"])
        self.assertEqual(response["generation_state"], "generated")
        self.assertEqual(response["recommendations"][0]["source_url"], source["source_url"])
        generator.generate.assert_called_once_with(context)

    def test_invalid_source_and_transport_fall_back_to_the_same_quotes(self):
        baseline = self.small.answer(EXAMPLE)["recommendations"]
        generator = Mock()
        generator.generate.return_value = {
            "status": "ok",
            "recommendations": [
                {
                    "tool_id": baseline[0]["tool_id"],
                    "reason": "Описание не привязано к доступному источнику.",
                    "source_ids": ["unknown"],
                }
            ],
        }
        response = self.small.answer(EXAMPLE, generator, all_catalog=True)
        self.assertEqual(response["generation_state"], "fallback")
        self.assertEqual(response["recommendations"], baseline)
        generator.generate.side_effect = TimeoutError()
        response = self.small.answer(EXAMPLE, generator)
        self.assertEqual(response["generation_state"], "fallback")
        self.assertEqual(response["recommendations"], baseline)


if __name__ == "__main__":
    unittest.main()
