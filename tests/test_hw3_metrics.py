"""Hand-computed ranking and calibration edge cases; no training data dependency."""

import json
import math
import unittest

import numpy as np
import pandas as pd

from scripts.hw3_metrics import evaluate_rankings, select_refusal_threshold


def query(query_id, family_id, relevance, *, support=None, scores=None, split="validation"):
    n = len(relevance)
    scores = list(range(n, 0, -1)) if scores is None else scores
    support = scores if support is None else support
    return pd.DataFrame(
        {
            "query_id": [query_id] * n,
            "family_id": [family_id] * n,
            "split": [split] * n,
            "tool_id": [f"t{i}" for i in range(n)],
            "relevance": relevance,
            "score": scores,
            "bm25_score": support,
        }
    )


class RankingMetricTests(unittest.TestCase):
    def evaluate(self, rows, **kwargs):
        return evaluate_rankings(rows, expected_candidates=6, **kwargs)

    def test_graded_ndcg_recall_and_mrr_match_hand_calculation(self):
        details, summary = self.evaluate(query("q1", "f1", [0, 1, 2, 0, 0, 0]))
        expected = (1 / math.log2(3) + 3 / math.log2(4)) / (3 + 1 / math.log2(3))
        self.assertAlmostEqual(summary["query_ndcg_at5"], expected)
        self.assertEqual(summary["family_recall_at3"], 1)
        self.assertEqual(summary["family_precision_at3"], 2 / 3)
        self.assertEqual(summary["query_mrr"], 0.5)
        self.assertEqual(details.iloc[0].top3, "t0|t1|t2")

    def test_recall_denominator_includes_relevant_candidates_outside_top3(self):
        _, summary = self.evaluate(query("q1", "f1", [1, 1, 1, 1, 0, 0]))
        self.assertEqual(summary["query_recall_at3"], 0.75)

    def test_score_ties_preserve_input_order_and_mrr_at3_is_explicit(self):
        rows = query("q1", "f1", [0, 0, 0, 2, 0, 0], scores=[1] * 6)
        details, summary = self.evaluate(rows)
        self.assertEqual(details.iloc[0].top3, "t0|t1|t2")
        self.assertEqual(summary["query_mrr"], 0.25)
        self.assertEqual(summary["query_mrr_at3"], 0)
        self.assertEqual(summary["query_hit_at3"], 0)
        reordered, _ = self.evaluate(rows.iloc[::-1])
        self.assertEqual(reordered.iloc[0].top3, "t5|t4|t3")

    def test_family_means_do_not_overweight_larger_families(self):
        rows = pd.concat(
            [query(f"q{i}", "large", [2, 0, 0, 0, 0, 0]) for i in range(3)]
            + [query("q4", "small", [0, 0, 0, 0, 2, 0]), query("q5", "none", [0] * 6)],
            ignore_index=True,
        )
        details, summary = self.evaluate(rows)
        self.assertEqual(summary["query_recall_at3"], 0.75)
        self.assertEqual(summary["family_recall_at3"], 0.5)
        self.assertEqual(summary["n_answerable_families"], 2)
        self.assertTrue(details.loc[~details.answerable, "ndcg_at5"].isna().all())

    def test_all_no_answer_ranking_is_undefined_not_perfect_and_summary_is_json_safe(self):
        rows = query("q1", "none", [0] * 6, support=[0] * 6)
        details, summary = self.evaluate(rows, apply_gate=True, threshold=0)
        self.assertTrue(details.iloc[0].refused)
        self.assertTrue(math.isnan(details.iloc[0].recall_at3))
        self.assertIsNone(summary["query_ndcg_at5"])
        self.assertIsNone(summary["family_balanced_success"])
        self.assertEqual(summary["family_correct_refusal"], 1)
        json.dumps(summary, allow_nan=False)

    def test_empty_eligible_answerable_query_is_a_quality_failure(self):
        rows = query("q1", "f1", [2, 0, 0, 0, 0, 0], support=[0] * 6, scores=[100] * 6)
        details, summary = self.evaluate(rows, apply_gate=True, threshold=0)
        self.assertEqual(details.iloc[0].top3, "")
        self.assertEqual(details.iloc[0].returned_count, 0)
        self.assertEqual(summary["query_recall_at3"], 0)
        self.assertEqual(summary["query_ndcg_at5"], 0)
        self.assertEqual(summary["family_false_refusal"], 1)
        self.assertEqual(summary["n_zero_support_queries"], 1)

    def test_gate_filters_each_candidate_and_does_not_treat_coverage_as_relevance(self):
        rows = query(
            "q1",
            "f1",
            [0, 2, 0, 0, 0, 0],
            support=[2, 0.1, 0, 0, 0, 0],
            scores=[1, 100, 0, 0, 0, 0],
        )
        details, summary = self.evaluate(rows, apply_gate=True, threshold=1)
        self.assertEqual(details.iloc[0].top3, "t0")
        self.assertEqual(summary["family_answerable_coverage"], 1)
        self.assertEqual(summary["family_hit_at3"], 0)
        self.assertEqual(summary["family_ndcg_at5"], 0)

    def test_gate_threshold_is_inclusive_but_zero_support_is_always_excluded(self):
        rows = query("q1", "f1", [2, 0, 0, 0, 0, 0], support=[1, 0, 0, 0, 0, 0])
        details, _ = self.evaluate(rows, apply_gate=True, threshold=1)
        self.assertEqual(details.iloc[0].eligible_candidates, 1)
        above, _ = self.evaluate(rows, apply_gate=True, threshold=float(np.nextafter(1.0, np.inf)))
        self.assertTrue(above.iloc[0].refused)

    def test_raw_ranking_needs_no_support_and_inputs_are_not_mutated(self):
        rows = query("q1", "f1", [2, 0, 0, 0, 0, 0]).drop(columns="bm25_score")
        original = rows.copy(deep=True)
        self.evaluate(rows)
        pd.testing.assert_frame_equal(rows, original)
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.evaluate(rows, apply_gate=True)
        with self.assertRaisesRegex(ValueError, "apply_gate"):
            self.evaluate(rows, threshold=0)

    def test_invalid_candidates_scores_and_inconsistent_metadata_are_rejected(self):
        base = query("q1", "f1", [2, 0, 0, 0, 0, 0])
        variants = []
        variants.append(base.iloc[:-1])
        variants.append(pd.concat([base, base.iloc[:1]], ignore_index=True))
        for column, value in [
            ("score", np.nan),
            ("bm25_score", -1),
            ("relevance", 3),
            ("family_id", "different"),
            ("tool_id", ""),
        ]:
            rows = base.copy()
            rows.loc[0, column] = value
            variants.append(rows)
        rows = base.assign(answerable=False)
        variants.append(rows)
        rows = base.assign(has_lexical_match=False)
        variants.append(rows)
        for rows in variants:
            with self.subTest(rows=rows.to_dict("records")):
                with self.assertRaises(ValueError):
                    self.evaluate(rows, apply_gate=True)
        with self.assertRaisesRegex(ValueError, "Answerability"):
            self.evaluate(pd.concat([base, query("q2", "f1", [0] * 6)], ignore_index=True))
        with self.assertRaisesRegex(ValueError, "cross splits"):
            self.evaluate(pd.concat([base, query("q2", "f1", [2, 0, 0, 0, 0, 0], split="test")]))
        changed_catalog = query("q2", "f2", [2, 0, 0, 0, 0, 0])
        changed_catalog.loc[0, "tool_id"] = "not_in_catalog"
        with self.assertRaisesRegex(ValueError, "complete candidate catalog"):
            self.evaluate(pd.concat([base, changed_catalog]))


class ThresholdSelectionTests(unittest.TestCase):
    def choose(self, rows):
        return select_refusal_threshold(rows, expected_candidates=6)

    def test_threshold_separates_classes_and_includes_refuse_all_boundary(self):
        rows = pd.concat(
            [
                query("answer", "fa", [2, 0, 0, 0, 0, 0], support=[2, 0, 0, 0, 0, 0]),
                query("none", "fn", [0] * 6, support=[1, 0, 0, 0, 0, 0]),
            ],
            ignore_index=True,
        )
        threshold, trials = self.choose(rows)
        self.assertEqual(threshold, 1.5)
        self.assertEqual(trials.loc[trials.selected, "family_balanced_success"].iloc[0], 1)
        self.assertGreater(trials.threshold.max(), 2)
        self.assertEqual(trials.iloc[-1].n_refused_queries, 2)
        self.assertTrue(np.isfinite(trials.threshold).all())
        json.dumps(trials.to_dict("records"), allow_nan=False)

    def test_equal_optima_choose_lower_threshold_and_preserve_coverage(self):
        rows = pd.concat(
            [
                query("answer", "fa", [2, 0, 0, 0, 0, 0], support=[1, 0, 0, 0, 0, 0]),
                query("none", "fn", [0] * 6, support=[2, 0, 0, 0, 0, 0]),
            ],
            ignore_index=True,
        )
        threshold, trials = self.choose(rows)
        self.assertEqual(threshold, 0)
        self.assertEqual(trials.loc[trials.selected, "family_answerable_coverage"].iloc[0], 1)

    def test_threshold_objective_weights_families_equally_within_each_class(self):
        rows = pd.concat(
            [
                *[
                    query(f"large{i}", "large", [2, 0, 0, 0, 0, 0], support=[3, 0, 0, 0, 0, 0])
                    for i in range(3)
                ],
                query("small", "small", [2, 0, 0, 0, 0, 0], support=[1, 0, 0, 0, 0, 0]),
                query("none", "none", [0] * 6, support=[2, 0, 0, 0, 0, 0]),
            ],
            ignore_index=True,
        )
        threshold, trials = self.choose(rows)
        chosen = trials.loc[trials.selected].iloc[0]
        self.assertEqual(threshold, 2.5)
        self.assertEqual(chosen.family_balanced_success, 0.75)
        self.assertEqual(chosen.query_balanced_success, 0.875)

    def test_only_validation_and_both_answerability_groups_are_accepted(self):
        base = query("answer", "fa", [2, 0, 0, 0, 0, 0])
        other = query("none", "fn", [0] * 6)
        for rows in [
            base,
            other,
            pd.concat([base, other]).assign(split="test"),
            pd.concat([base, other.assign(split="train")]),
        ]:
            with self.subTest(rows=rows.to_dict("records")):
                with self.assertRaises(ValueError):
                    self.choose(rows)

    def test_all_zero_support_does_not_create_false_matches(self):
        rows = pd.concat(
            [
                query("answer", "fa", [2, 0, 0, 0, 0, 0], support=[0] * 6),
                query("none", "fn", [0] * 6, support=[0] * 6),
            ],
            ignore_index=True,
        )
        threshold, trials = self.choose(rows)
        self.assertEqual(threshold, 0)
        self.assertEqual(len(trials), 1)
        self.assertEqual(trials.iloc[0].family_answerable_coverage, 0)
        self.assertEqual(trials.iloc[0].family_correct_refusal, 1)
        self.assertEqual(trials.iloc[0].family_balanced_success, 0.5)


if __name__ == "__main__":
    unittest.main()
