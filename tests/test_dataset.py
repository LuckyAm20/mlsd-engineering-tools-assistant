"""Data-contract and split regression checks for the HW2 validation extension."""

import copy
import hashlib
import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from scripts.build_dataset import (
    JUDGMENT_FIELDS,
    QUERY_FIELDS,
    ROOT,
    SCENARIO_FIELDS,
    VALIDATION_FIELDS,
    build_dataset,
    check_outputs,
    expected_outputs,
    read_csv,
    render_csv,
)


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tools = read_csv(ROOT / "data/raw/tools.csv")
        cls.scenarios = read_csv(ROOT / "data/raw/query_scenarios.csv", SCENARIO_FIELDS)
        cls.extension = read_csv(ROOT / "data/raw/validation_scenarios.csv", VALIDATION_FIELDS)
        cls.queries, cls.judgments = build_dataset(cls.tools, cls.scenarios, cls.extension)

    def test_original_queries_and_numeric_judgments_remain_frozen(self):
        fixture = json.loads((ROOT / "tests/fixtures/original_dataset.json").read_text())
        original_ids = set(fixture["original_query_ids"])
        queries = [row for row in self.queries if row["query_id"] in original_ids]
        judgments = [
            {field: row[field] for field in fixture["relevance_fields"]}
            for row in self.judgments
            if row["query_id"] in original_ids
        ]
        self.assertEqual(len(queries), 51)
        self.assertEqual(len(judgments), 918)
        self.assertEqual(
            hashlib.sha256(render_csv(QUERY_FIELDS, queries)).hexdigest(), fixture["queries_sha256"]
        )
        self.assertEqual(
            hashlib.sha256(render_csv(fixture["relevance_fields"], judgments)).hexdigest(),
            fixture["relevance_sha256"],
        )
        for path, digest in fixture["raw_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), digest)

    def test_family_split_and_complete_unique_tool_coverage(self):
        self.assertEqual(
            Counter(q["split"] for q in self.queries), {"train": 33, "validation": 30, "test": 9}
        )
        family_splits, family_sizes, query_tools = defaultdict(set), Counter(), defaultdict(set)
        for query in self.queries:
            family_splits[query["family_id"]].add(query["split"])
            family_sizes[query["family_id"]] += 1
        self.assertEqual(len(family_splits), 24)
        self.assertEqual(set(family_sizes.values()), {3})
        self.assertTrue(all(len(parts) == 1 for parts in family_splits.values()))
        for row in self.judgments:
            self.assertNotIn(row["tool_id"], query_tools[row["query_id"]])
            query_tools[row["query_id"]].add(row["tool_id"])
        tool_ids = {tool["tool_id"] for tool in self.tools}
        self.assertEqual(len(query_tools), len(self.queries))
        self.assertTrue(all(ids == tool_ids for ids in query_tools.values()))

    def test_validation_contains_answerable_and_no_answer_families(self):
        positive_queries = {row["query_id"] for row in self.judgments if row["relevance"] > 0}
        counts = Counter(
            (query["split"], query["query_id"] in positive_queries) for query in self.queries
        )
        self.assertEqual(counts[("validation", True)], 18)
        self.assertEqual(counts[("validation", False)], 12)
        self.assertEqual(counts[("test", False)], 3)
        categories = {q["category"] for q in self.queries if q["split"] == "validation"}
        self.assertTrue({"network", "http", "performance"} <= categories)
        for scenario in self.extension:
            ids = {q["query_id"] for q in self.queries if q["family_id"] == scenario["family_id"]}
            self.assertEqual(len(ids), 3)
            self.assertEqual(bool(ids & positive_queries), scenario["answerable"] == "true")

    def test_review_provenance_distinguishes_dataset_parts(self):
        extension_families = {row["family_id"] for row in self.extension}
        extension_status = {row["family_id"]: row["review_status"] for row in self.extension}
        family_by_query = {row["query_id"]: row["family_id"] for row in self.queries}
        original_ids = {
            q["query_id"] for q in self.queries if q["family_id"] not in extension_families
        }
        for query in self.queries:
            if query["family_id"] in extension_families:
                self.assertEqual(query["split"], "validation")
                self.assertEqual(query["origin"], "validation_scenario")
        for row in self.judgments:
            original = row["query_id"] in original_ids
            status = (
                "author_domain_expert"
                if original
                else extension_status[family_by_query[row["query_id"]]]
            )
            self.assertEqual(
                row["reviewed_by_domain_expert"], str(status == "author_domain_expert").lower()
            )
            self.assertEqual(
                row["annotation_source"], "author" if original else "validation_extension"
            )
            self.assertEqual(
                row["review_status"],
                status,
            )
            self.assertEqual(row["independently_reviewed"], "false")

    def test_rejects_invalid_scenario_contracts(self):
        alterations = [
            {"relevance_2": "missing_tool"},
            {"relevance_1": self.extension[0]["relevance_2"]},
            {"query_1": "  "},
            {"query_1": "  " + self.scenarios[0]["query_1"].upper() + "  "},
            {"family_id": self.scenarios[0]["family_id"]},
            {"answerable": "false"},
            {"answerable": "maybe"},
            {"review_status": "independent_expert"},
            {"rationale": ""},
            {"category": "unknown"},
        ]
        for change in alterations:
            with self.subTest(change=change):
                extension = copy.deepcopy(self.extension)
                extension[0].update(change)
                with self.assertRaises(ValueError):
                    build_dataset(self.tools, self.scenarios, extension)
        extension = copy.deepcopy(self.extension)
        extension[0].pop("rationale")
        with self.assertRaisesRegex(ValueError, "fields"):
            build_dataset(self.tools, self.scenarios, extension)
        with self.assertRaisesRegex(ValueError, "Tool IDs"):
            build_dataset(self.tools + [self.tools[0]], self.scenarios, self.extension)

    def test_author_confirmation_preserves_validation_source(self):
        extension = copy.deepcopy(self.extension)
        extension[0]["review_status"] = "proposed_for_author_validation"
        pending_queries, pending_judgments = build_dataset(self.tools, self.scenarios, extension)
        pending_ids = {
            q["query_id"] for q in pending_queries if q["family_id"] == extension[0]["family_id"]
        }
        pending = [row for row in pending_judgments if row["query_id"] in pending_ids]
        self.assertTrue(all(row["reviewed_by_domain_expert"] == "false" for row in pending))
        extension[0]["review_status"] = "author_domain_expert"
        queries, judgments = build_dataset(self.tools, self.scenarios, extension)
        ids = {q["query_id"] for q in queries if q["family_id"] == extension[0]["family_id"]}
        reviewed = [row for row in judgments if row["query_id"] in ids]
        self.assertTrue(all(row["reviewed_by_domain_expert"] == "true" for row in reviewed))
        self.assertTrue(all(row["annotation_source"] == "validation_extension" for row in reviewed))
        self.assertTrue(all(row["independently_reviewed"] == "false" for row in reviewed))

    def test_generation_is_deterministic_and_processed_files_match(self):
        queries, judgments = build_dataset(self.tools, self.scenarios, self.extension)
        self.assertEqual(render_csv(QUERY_FIELDS, queries), render_csv(QUERY_FIELDS, self.queries))
        self.assertEqual(
            render_csv(JUDGMENT_FIELDS, judgments), render_csv(JUDGMENT_FIELDS, self.judgments)
        )
        check_outputs(expected_outputs())

    def test_check_detects_stale_or_missing_files_without_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "queries.csv"
            with self.assertRaises(ValueError):
                check_outputs({path: b"expected\n"})
            self.assertFalse(path.exists())
            path.write_bytes(b"stale\n")
            with self.assertRaises(ValueError):
                check_outputs({path: b"expected\n"})
            self.assertEqual(path.read_bytes(), b"stale\n")

    def test_csv_reader_rejects_schema_and_row_width_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.csv"
            for payload in ["a,b\nx\n", "a,b\nx,y,z\n"]:
                path.write_text(payload)
                with self.assertRaisesRegex(ValueError, "Malformed"):
                    read_csv(path, ["a", "b"])
            with self.assertRaisesRegex(ValueError, "schema"):
                read_csv(path, ["wrong"])


if __name__ == "__main__":
    unittest.main()
