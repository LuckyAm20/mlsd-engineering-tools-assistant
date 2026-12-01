"""Regression checks for shared text features and supervised ranking models."""

import math
import pickle
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.hw3_rankers import (
    FEATURES,
    BM25Index,
    CatalogFeatures,
    LambdaMARTRanker,
    LogisticPointwise,
    normalize_text,
    tokenize,
)


def sample_tools():
    return pd.DataFrame(
        {
            "tool_id": ["disk", "network", "process", "http"],
            "name": ["DiskCheck", "NetworkCheck", "ProcessCheck", "HttpCheck"],
            "description_ru": [
                "Проверка здоровья диска и ошибок накопителя",
                "Измерение скорости сети и потерь пакетов",
                "Трассировка системных вызовов процесса",
                "Получение HTTP заголовков и статуса ответа",
            ],
            "description_en": [
                "Disk health storage errors",
                "Network bandwidth packet loss",
                "Process system call tracing",
                "HTTP response headers and status",
            ],
        }
    )


def sample_queries():
    texts = [
        "ошибки накопителя",
        "проверить здоровье диска",
        "disk health",
        "скорость сети",
        "потери пакетов",
        "network bandwidth",
        "системные вызовы процесса",
        "трассировка процесса",
        "system call tracing",
        "статус HTTP ответа",
        "HTTP заголовки",
        "HTTP response headers",
    ]
    return pd.DataFrame(
        {"query_id": [f"q{index:02d}" for index in range(len(texts))], "query_text": texts}
    )


def sample_training(catalog):
    queries = sample_queries()
    pairs = catalog.transform(queries)
    target_by_query = dict(
        zip(
            queries.query_id,
            ["disk"] * 3 + ["network"] * 3 + ["process"] * 3 + ["http"] * 3,
            strict=True,
        )
    )
    pairs["relevance"] = [
        2 if target_by_query[query_id] == tool_id else 0
        for query_id, tool_id in pairs[["query_id", "tool_id"]].itertuples(index=False, name=None)
    ]
    return pairs


class TextFeatureTests(unittest.TestCase):
    def test_format_aliases_are_shared_and_technical_languages_stay_distinct(self):
        self.assertEqual(
            tokenize("I/O stress-ng NODE_EXPORTER"),
            tokenize("IO stress_ng node-exporter"),
        )
        self.assertEqual(normalize_text("C++ C# C"), "cpp csharp c")
        self.assertEqual(normalize_text("Wi-Fi"), normalize_text("wifi"))
        self.assertEqual(tokenize("ОШИБКИ накопителя"), tokenize("ошибка накопителей"))

    def test_positive_bm25_idf_even_when_all_documents_contain_the_term(self):
        index = BM25Index([["linux", "disk"], ["linux", "network"]])
        self.assertGreater(index.idf["linux"], 0)
        self.assertTrue(np.all(index.score(["linux"]) > 0))
        np.testing.assert_array_equal(index.score(["unknown"]), np.zeros(2))
        np.testing.assert_array_equal(index.score(["linux", "linux"]), index.score(["linux"]))

    def test_bm25_matches_the_declared_formula(self):
        index = BM25Index([["disk", "disk"], ["network"]])
        expected = math.log1p(1.5 / 1.5) * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 2 / 1.5))
        self.assertAlmostEqual(index.score(["disk"])[0], expected)
        self.assertEqual(index.score(["disk"])[1], 0)

    def test_bm25_supports_single_document_and_empty_individual_documents(self):
        self.assertGreater(BM25Index([["disk"]]).score(["disk"])[0], 0)
        scores = BM25Index([[], ["disk"]], b=1.0).score(["disk"])
        self.assertEqual(scores[0], 0)
        self.assertTrue(np.isfinite(scores).all())
        with self.assertRaisesRegex(ValueError, "searchable"):
            BM25Index([[], []])

    def test_transform_does_not_fit_on_queries_or_copy_annotation_columns(self):
        catalog = CatalogFeatures(sample_tools())
        vocabulary = dict(catalog.word_vectorizer.vocabulary_)
        queries = pd.DataFrame(
            {
                "query_id": ["outside"],
                "query_text": ["несуществующийтерминzz"],
                "category": ["disk"],
                "relevance": [2],
                "split": ["test"],
            }
        )
        features = catalog.transform(queries)
        self.assertEqual(catalog.word_vectorizer.vocabulary_, vocabulary)
        self.assertEqual(list(features.columns), ["query_id", "tool_id", *FEATURES])
        self.assertTrue(features.tfidf_word.eq(0).all())
        self.assertTrue(features.bm25_bilingual.eq(0).all())

    def test_catalog_input_order_does_not_change_features(self):
        original = CatalogFeatures(sample_tools()).transform(sample_queries())
        shuffled = CatalogFeatures(sample_tools().sample(frac=1, random_state=19)).transform(
            sample_queries()
        )
        pd.testing.assert_frame_equal(original, shuffled)
        restored = pickle.loads(pickle.dumps(CatalogFeatures(sample_tools())))
        pd.testing.assert_frame_equal(original, restored.transform(sample_queries()))

    def test_invalid_catalog_and_duplicate_queries_fail_clearly(self):
        tools = sample_tools()
        tools.loc[0, "description_ru"] = " "
        with self.assertRaisesRegex(ValueError, "description_ru"):
            CatalogFeatures(tools)
        catalog = CatalogFeatures(sample_tools())
        queries = sample_queries()
        queries.loc[1, "query_id"] = queries.loc[0, "query_id"]
        with self.assertRaisesRegex(ValueError, "Duplicate query_id"):
            catalog.transform(queries)


class SupervisedRankerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = CatalogFeatures(sample_tools())
        cls.pairs = sample_training(cls.catalog)

    def test_lambdamart_receives_sorted_contiguous_query_groups(self):
        model = LambdaMARTRanker()
        shuffled = self.pairs.sample(frac=1, random_state=8)
        with patch.object(model.estimator, "fit") as fit:
            model.fit(shuffled)
        matrix, target = fit.call_args.args
        expected = self.pairs.sort_values(["query_id", "tool_id"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(matrix, expected[FEATURES])
        pd.testing.assert_series_equal(target, expected.relevance)
        np.testing.assert_array_equal(fit.call_args.kwargs["group"], np.full(12, 4))

    def test_models_learn_and_preserve_predictions_after_serialization(self):
        for model in [
            LogisticPointwise(),
            LambdaMARTRanker({"n_estimators": 20, "min_child_samples": 2, "num_leaves": 3}),
        ]:
            with self.subTest(model=type(model).__name__):
                model.fit(self.pairs)
                scores = model.predict(self.pairs)
                self.assertEqual(scores.shape, (len(self.pairs),))
                self.assertTrue(np.isfinite(scores).all())
                self.assertGreater(float(np.ptp(scores)), 0)
                restored = pickle.loads(pickle.dumps(model))
                np.testing.assert_array_equal(scores, restored.predict(self.pairs))
                if isinstance(model, LogisticPointwise):
                    self.assertEqual(model.feature_weights_.shape, (len(FEATURES),))
                else:
                    self.assertEqual(model.feature_importances_.shape, (len(FEATURES),))

    def test_prediction_ignores_metadata_and_label_columns(self):
        model = LogisticPointwise().fit(self.pairs)
        changed = self.pairs.assign(
            query_id="arbitrary", tool_id="arbitrary", category="changed", relevance=0
        )
        np.testing.assert_array_equal(model.predict(self.pairs), model.predict(changed))

    def test_invalid_training_pairs_and_nonfinite_prediction_features_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate query-tool"):
            LogisticPointwise().fit(pd.concat([self.pairs, self.pairs.iloc[:1]]))
        with self.assertRaisesRegex(ValueError, "relevance grades"):
            LambdaMARTRanker().fit(self.pairs.assign(relevance=3))
        with self.assertRaisesRegex(ValueError, "different relevance"):
            LambdaMARTRanker().fit(self.pairs.assign(relevance=0))
        model = LogisticPointwise().fit(self.pairs)
        invalid = self.pairs.copy()
        invalid.loc[0, FEATURES[0]] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            model.predict(invalid)


if __name__ == "__main__":
    unittest.main()
