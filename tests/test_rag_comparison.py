import json
import unittest
from unittest.mock import patch

from scripts.evaluate_rag_demo import ROOT, run_comparison

SHORT = "retrieved_top3"
WIDE = "expanded_top10"


class FixtureGenerator:
    def generate(self, context: dict) -> dict:
        sources = context["sources"]
        if "статический анализ путей" in context["query_text"] and len(sources) > 3:
            raise ValueError("Simulated invalid response to the wider context")
        source = sources[0]
        return {
            "status": "ok",
            "recommendations": [
                {
                    "tool_id": source["tool_id"],
                    "source_ids": [source["source_id"]],
                    "reason": "Тестовый ответ.",
                },
            ],
        }


class RagComparisonTests(unittest.TestCase):
    def test_expanded_comparison_uses_the_complete_test_and_shared_gate(self):
        report = run_comparison(catalog_size=100)
        self.assertEqual(report["slice"]["n_queries"], 60)
        self.assertEqual(report["slice"]["n_families"], 20)
        self.assertEqual(report["n_queries_with_different_contexts"], 41)
        self.assertIsNone(report["paired_generated"]["quality"])
        self.assertIsNone(report["service_outputs_including_fallback"])
        for condition, hits in ((SHORT, 33), (WIDE, 40)):
            diagnostic = report["context_diagnostics"][condition]
            self.assertEqual(diagnostic["n_answerable"], 45)
            self.assertEqual(diagnostic["n_no_answer"], 15)
            self.assertEqual(diagnostic["n_answerable_context_hits"], hits)
            self.assertEqual(diagnostic["n_false_refusals"], 5)
            self.assertEqual(diagnostic["n_false_admissions"], 1)
            self.assertEqual(diagnostic["n_correct_refusals"], 14)
        self.assertIsNone(report["context_diagnostics"][WIDE]["answerable_recall_at3"])
        for query in report["queries"]:
            with self.subTest(query=query["query_id"]):
                short = query["contexts"][SHORT]["sources"]
                wide = query["contexts"][WIDE]["sources"]
                self.assertEqual(bool(short), bool(wide))
                self.assertEqual(short, wide[: len(short)])
                self.assertLessEqual(len(wide), 10)

    def test_generated_pairs_exclude_one_sided_fallback(self):
        with patch("scripts.rag_generation.OllamaGenerator", return_value=FixtureGenerator()):
            report = run_comparison(catalog_size=100, model="fixture")
        self.assertEqual(report["paired_generated"]["n_queries"], 40)
        self.assertNotIn("q333", report["paired_generated"]["query_ids"])
        self.assertEqual(report["generation_counts"][WIDE]["fallback"], 1)
        fallback = next(row for row in report["queries"] if row["query_id"] == "q333")
        self.assertEqual(fallback["answers"][WIDE]["generation_state"], "fallback")
        self.assertEqual(
            [item["tool_id"] for item in fallback["answers"][WIDE]["recommendations"]],
            fallback["contexts"][SHORT]["retrieved_tool_ids"],
        )
        self.assertEqual(report["service_outputs_including_fallback"][WIDE]["n_queries"], 60)

    def test_default_comparison_preserves_the_archived_18_tool_contexts(self):
        original = json.loads((ROOT / "reports/rag/hw3-rag-qwen.json").read_text(encoding="utf-8"))
        repeated = run_comparison(include_context=True)
        self.assertEqual(repeated["slice"], original["slice"])
        self.assertEqual(repeated["catalog_version"], original["catalog_version"])
        self.assertEqual(
            [row["contexts"] for row in repeated["queries"]],
            [row["contexts"] for row in original["queries"]],
        )


if __name__ == "__main__":
    unittest.main()
