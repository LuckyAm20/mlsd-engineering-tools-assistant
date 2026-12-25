"""Expanded benchmark contracts, using a tiny catalog independent of HW3 models."""

import copy
import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from scripts.build_hw3_100 import (
    ANNOTATION_ORIGIN,
    LABEL_FIELDS,
    QUERY_FIELDS,
    REVIEW_STATUS,
    build_dataset,
    check_outputs,
    read_csv,
    render_csv,
)


def tool(tool_id):
    return {
        "tool_id": tool_id,
        "name": tool_id,
        "category": "toy",
        "description_ru": f"Описание {tool_id}",
        "description_en": f"Description {tool_id}",
        "source_url": f"https://example.org/{tool_id}",
        "source_type": "test_fixture",
    }


def scenario(family, split, direct=(), partial=()):
    return {
        "family_id": family,
        "split": split,
        "category": "toy",
        "query_1": f"Задача {family} первая формулировка",
        "query_2": f"Задача {family} вторая формулировка",
        "query_3": f"Задача {family} третья формулировка",
        "relevance_2": ";".join(direct),
        "relevance_1": ";".join(partial),
        "evidence": json.dumps({key: f"https://example.org/{key}" for key in (*direct, *partial)}),
        "rationale": "Функциональное соответствие описанию задачи, не совпадение названия.",
        "annotation_origin": ANNOTATION_ORIGIN,
        "review_status": REVIEW_STATUS,
    }


class ExpandedBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.tools = [tool("old_a"), tool("old_b")]
        self.extension = [tool("new_a"), tool("new_b")]
        self.scenarios = [
            scenario("legacy_train", "train", ("old_a",)),
            scenario("legacy_val", "validation", ("old_b",)),
            scenario("new_a_intent", "train", ("new_a",), ("old_b",)),
            scenario("new_b_intent", "test", ("new_b",)),
            scenario("no_answer_val", "validation"),
            scenario("no_answer_test", "test"),
        ]
        self.frozen_queries, self.frozen_labels = [], []
        for row in self.scenarios[:2]:
            for version in range(1, 4):
                query_id = f"q{len(self.frozen_queries) + 1:03d}"
                self.frozen_queries.append(
                    {
                        "query_id": query_id,
                        "family_id": row["family_id"],
                        "category": row["category"],
                        "split": row["split"],
                        "query_text": row[f"query_{version}"],
                        "origin": "legacy",
                    }
                )
                for item in self.tools:
                    self.frozen_labels.append(
                        {
                            "query_id": query_id,
                            "tool_id": item["tool_id"],
                            "relevance": "2" if item["tool_id"] == row["relevance_2"] else "0",
                        }
                    )

    def build(self, **overrides):
        arguments = {
            "tools": self.tools,
            "extension": self.extension,
            "scenarios": self.scenarios,
            "frozen_queries": self.frozen_queries,
            "frozen_labels": self.frozen_labels,
            "expected_catalog_size": 4,
        }
        arguments.update(overrides)
        return build_dataset(**arguments)

    def test_complete_catalog_product_and_frozen_queries_are_preserved(self):
        queries, labels = self.build()
        self.assertEqual(len(queries), 18)
        self.assertEqual(len(labels), 72)
        self.assertEqual(queries[:6], self.frozen_queries)
        self.assertEqual([q["query_id"] for q in queries[6:]], [f"q{i:03d}" for i in range(7, 19)])
        query_tools = defaultdict(list)
        for label in labels:
            query_tools[label["query_id"]].append(label["tool_id"])
        self.assertTrue(
            all(ids == ["old_a", "old_b", "new_a", "new_b"] for ids in query_tools.values())
        )
        self.assertEqual(
            Counter(q["family_id"] for q in queries),
            {row["family_id"]: 3 for row in self.scenarios},
        )
        self.assertEqual({q["split"] for q in queries}, {"train", "validation", "test"})
        expanded = {(r["query_id"], r["tool_id"]): r["relevance"] for r in labels}
        for old in self.frozen_labels:
            self.assertEqual(expanded[(old["query_id"], old["tool_id"])], int(old["relevance"]))

    def test_new_catalog_matches_can_make_a_legacy_no_answer_family_answerable(self):
        for label in self.frozen_labels:
            if int(label["query_id"][1:]) > 3:
                label["relevance"] = "0"
        self.scenarios[1] = scenario("legacy_val", "validation", ("new_b",))
        queries, labels = self.build()
        self.assertEqual(queries[:6], self.frozen_queries)
        old_query_ids = {row["query_id"] for row in self.frozen_queries[3:]}
        self.assertTrue(
            all(
                r["relevance"] == 2
                for r in labels
                if r["query_id"] in old_query_ids and r["tool_id"] == "new_b"
            )
        )
        self.assertTrue(
            all(
                r["relevance"] == 0
                for r in labels
                if r["query_id"] in old_query_ids and r["tool_id"].startswith("old_")
            )
        )

    def test_exclusion_scope_and_review_provenance(self):
        queries, labels = self.build()
        no_answer = {q["query_id"] for q in queries if q["family_id"].startswith("no_answer")}
        for label in labels:
            self.assertEqual(label["annotation_origin"], ANNOTATION_ORIGIN)
            self.assertEqual(label["review_status"], "source_reviewed_v1")
            self.assertEqual(label["independently_reviewed"], "false")
            if not label["relevance"]:
                self.assertEqual(label["annotation_method"], "scope_exclusion")
                self.assertEqual(label["evidence_url"], "")
            else:
                self.assertEqual(label["annotation_method"], "source_capability_mapping")
                self.assertTrue(label["evidence_url"].startswith("https://"))
            if label["query_id"] in no_answer:
                self.assertEqual(label["relevance"], 0)

    def test_rejects_duplicate_unknown_conflicting_labels_or_missing_evidence(self):
        changes = [
            {"relevance_2": "new_a;new_a"},
            {"relevance_2": "missing"},
            {"relevance_1": "new_a"},
            {"relevance_2": "new_a;"},
            {"relevance_2": " new_a"},
            {"evidence": "{}"},
            {"evidence": "not JSON"},
            {
                "evidence": json.dumps(
                    {"new_a": "http://example.org/new_a", "old_b": "https://example.org/old_b"}
                )
            },
            {"review_status": "author_approved"},
            {"rationale": " "},
        ]
        for change in changes:
            with self.subTest(change=change):
                rows = copy.deepcopy(self.scenarios)
                rows[2].update(change)
                with self.assertRaises(ValueError):
                    self.build(scenarios=rows)

    def test_rejects_catalog_duplicates_and_frozen_grade_changes(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.build(extension=[tool("old_a"), tool("new_b")])
        with self.assertRaisesRegex(ValueError, "totaling"):
            self.build(expected_catalog_size=100)
        rows = copy.deepcopy(self.scenarios)
        rows[0] = scenario("legacy_train", "train", ("old_b",))
        with self.assertRaisesRegex(ValueError, "frozen legacy relevance"):
            self.build(scenarios=rows)
        with self.assertRaisesRegex(ValueError, "cover exactly"):
            self.build(frozen_labels=self.frozen_labels[:-1])

    def test_expanded_dataset_accepts_a_documented_correction_to_a_legacy_label(self):
        rows = copy.deepcopy(self.scenarios)
        rows[0] = scenario("legacy_train", "train", ("old_a",), ("old_b",))
        queries, labels = self.build(
            scenarios=rows, reviewed_changes={"legacy_train": {"old_b": [0, 1]}}
        )
        self.assertEqual(queries[:6], self.frozen_queries)
        old_b = next(
            row for row in labels if (row["query_id"], row["tool_id"]) == ("q001", "old_b")
        )
        self.assertEqual(old_b["relevance"], 1)
        self.assertEqual(self.frozen_labels[1]["relevance"], "0")

    def test_rejects_frozen_query_edits_family_reordering_and_cross_family_duplicates(self):
        for change in [
            {"query_1": "Изменённый исходный вопрос"},
            {"split": "test"},
            {"category": "changed"},
        ]:
            with self.subTest(change=change):
                rows = copy.deepcopy(self.scenarios)
                rows[0].update(change)
                with self.assertRaisesRegex(ValueError, "frozen query"):
                    self.build(scenarios=rows)
        with self.assertRaisesRegex(ValueError, "first"):
            self.build(scenarios=self.scenarios[1:] + self.scenarios[:1])
        rows = copy.deepcopy(self.scenarios)
        rows[2]["query_1"] = self.scenarios[0]["query_1"].upper() + "!!!"
        with self.assertRaisesRegex(ValueError, "duplicate normalized query"):
            self.build(scenarios=rows)
        rows = copy.deepcopy(self.scenarios)
        rows[-1]["family_id"] = rows[2]["family_id"]
        with self.assertRaisesRegex(ValueError, "scenario family"):
            self.build(scenarios=rows)

    def test_requires_direct_new_family_coverage_for_each_added_tool(self):
        rows = copy.deepcopy(self.scenarios)
        rows[2] = scenario("new_a_intent", "train", ("old_a",), ("new_a",))
        with self.assertRaisesRegex(ValueError, "without a direct new-family"):
            self.build(scenarios=rows)

    def test_validation_and_test_need_both_answerability_groups(self):
        for index in [-1, -2]:
            rows = copy.deepcopy(self.scenarios)
            original = rows[index]
            rows[index] = scenario(original["family_id"], original["split"], ("old_a",))
            with self.assertRaisesRegex(ValueError, "answerable and no-answer"):
                self.build(scenarios=rows)

    def test_deterministic_csv_and_nonmutating_stale_output_check(self):
        queries, labels = self.build()
        again_queries, again_labels = self.build()
        self.assertEqual(render_csv(QUERY_FIELDS, queries), render_csv(QUERY_FIELDS, again_queries))
        self.assertEqual(render_csv(LABEL_FIELDS, labels), render_csv(LABEL_FIELDS, again_labels))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "expanded.csv"
            expected = render_csv(LABEL_FIELDS, labels)
            with self.assertRaises(ValueError):
                check_outputs({path: expected})
            self.assertFalse(path.exists())
            path.write_bytes(b"stale\n")
            with self.assertRaises(ValueError):
                check_outputs({path: expected})
            self.assertEqual(path.read_bytes(), b"stale\n")
            path.write_bytes(expected)
            check_outputs({path: expected})
            loaded = read_csv(path, LABEL_FIELDS)
            self.assertEqual(len(loaded), len(labels))


if __name__ == "__main__":
    unittest.main()
