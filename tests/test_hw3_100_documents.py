"""Regression checks for the document side of the expanded benchmark."""

import csv
import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from scripts.run_hw3_100 import (
    MANIFESTS,
    MAX_CHUNKS,
    DocumentIndex,
    prepare_chunks,
    read_sources,
    reciprocal_signal,
)


class DocumentIndexTests(unittest.TestCase):
    def test_fragment_scores_aggregate_to_one_result_per_tool(self):
        index = DocumentIndex(
            ["b", "a"],
            {"a": "smart disk counters", "b": "route traffic metrics"},
        )
        self.assertEqual(index.tool_ids, ["a", "b"])
        scores = index.score_query("smart counters")
        self.assertGreater(scores[0], 0.0)
        self.assertEqual(scores[1], 0.0)

    def test_chunk_budget_retains_both_ends_of_a_long_document(self):
        text = "firstlabel " + ("body " * 4000) + "lastlabel"
        chunks = prepare_chunks(text)
        self.assertEqual(len(chunks), MAX_CHUNKS)
        self.assertIn("firstlabel", chunks[0])
        self.assertIn("lastlabel", chunks[-1])

    def test_fusion_gives_no_support_to_unmatched_tools(self):
        signal = reciprocal_signal(pd.Series([9.0, 0.0, 4.0, 9.0]))
        self.assertEqual(signal.iloc[1], 0.0)
        self.assertEqual(signal.iloc[0], signal.iloc[3])
        self.assertGreater(signal.iloc[0], signal.iloc[2])

    def test_verified_manifest_rejects_modified_source_bytes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data/raw").mkdir(parents=True)
            columns = ["tool_id", "artifact_type", "local_path", "sha256", "size_bytes"]
            for i, manifest_path in enumerate(MANIFESTS):
                payload = b"official tool manual"
                path = f"data/raw/source{i}.md"
                (root / path).write_bytes(payload)
                with (root / manifest_path).open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(columns)
                    writer.writerow(
                        [
                            f"tool{i}",
                            "document",
                            path,
                            hashlib.sha256(payload).hexdigest(),
                            len(payload),
                        ]
                    )
            self.assertEqual(set(read_sources(root, ["tool0", "tool1"])), {"tool0", "tool1"})
            (root / "data/raw/source1.md").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "Source hash mismatch"):
                read_sources(root, ["tool0", "tool1"])


if __name__ == "__main__":
    unittest.main()
