"""Deterministic catalog features and the trainable rankers used in HW3."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker
from nltk.stem.snowball import RussianStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
FEATURES = [
    "bm25_ru",
    "bm25_bilingual",
    "tfidf_word",
    "tfidf_char",
    "query_coverage",
    "token_jaccard",
    "name_overlap",
    "document_length",
]
BASELINE_FEATURES = ["bm25_ru", "bm25_bilingual", "tfidf_word", "tfidf_char"]
DEFAULT_LAMBDAMART_PARAMS = {
    "n_estimators": 100,
    "learning_rate": 0.05,
    "num_leaves": 7,
    "max_depth": 3,
    "min_child_samples": 15,
    "reg_lambda": 1.0,
    "lambdarank_truncation_level": 6,
}
STOP_WORDS = set(
    "а без бы в во для до за и из или к как какая какие какой на не но о об от по при с со "
    "у чем что чтобы это я нужно нужен нужна надо хочу the a an and or to of in for with is".split()
)
RUSSIAN_STEMMER = RussianStemmer()


def normalize_text(text: str) -> str:
    """Normalize spelling and format aliases, without query labels or tool-specific rules."""
    if not isinstance(text, str):
        raise ValueError("Expected a text string")
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    normalized = re.sub(r"\bi\s*[/\-]\s*o\b", "io", normalized)
    normalized = re.sub(r"\bwi[\s-]*fi\b", "wifi", normalized)
    normalized = re.sub(r"\bc\+\+(?![a-z0-9])", "cpp", normalized)
    normalized = re.sub(r"\bc#(?![a-z0-9])", "csharp", normalized)
    return " ".join(re.findall(r"[a-zа-я0-9]+", normalized))


def tokenize(text: str) -> list[str]:
    """Use the same tokens for queries and documents; stem Russian without downloads."""
    words = [word for word in normalize_text(text).split() if word not in STOP_WORDS]
    return [RUSSIAN_STEMMER.stem(word) if re.search("[а-я]", word) else word for word in words]


def _check_text(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("At least one row is required")
    for column in columns:
        if (
            not frame[column]
            .map(lambda value: isinstance(value, str) and bool(value.strip()))
            .all()
        ):
            raise ValueError(f"Expected nonempty text in {column}")


class BM25Index:
    """BM25 with positive log1p IDF, including terms present in every document."""

    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75):
        if not documents or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 needs documents, k1 > 0 and 0 <= b <= 1")
        self.k1 = k1
        self.b = b
        self.term_counts = [Counter(document) for document in documents]
        self.lengths = np.array([len(document) for document in documents], dtype=float)
        self.average_length = float(self.lengths.mean())
        if self.average_length == 0:
            raise ValueError("The catalog has no searchable tokens")
        document_frequency = Counter(term for document in documents for term in set(document))
        count = len(documents)
        self.idf = {
            term: math.log1p((count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }
        self.length_norm = k1 * (1 - b + b * self.lengths / self.average_length)

    def score(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(len(self.term_counts), dtype=float)
        for term in sorted(set(query_tokens)):
            if term in self.idf:
                counts = np.array([document.get(term, 0) for document in self.term_counts])
                frequency_weight = np.divide(
                    counts * (self.k1 + 1),
                    counts + self.length_norm,
                    out=np.zeros_like(scores),
                    where=counts > 0,
                )
                scores += self.idf[term] * frequency_weight
        return scores


class CatalogFeatures:
    """Fit unsupervised text statistics on the frozen catalog, then transform queries."""

    def __init__(self, tools: pd.DataFrame):
        _check_text(tools, ["tool_id", "name", "description_ru", "description_en"])
        if not tools.tool_id.is_unique:
            raise ValueError("Duplicate tool_id")
        self.tools = tools.sort_values("tool_id").reset_index(drop=True).copy()
        russian = self.tools.name + " " + self.tools.description_ru
        bilingual = russian + " " + self.tools.description_en
        self.ru_tokens = [tokenize(document) for document in russian]
        self.tokens = [tokenize(document) for document in bilingual]
        self.token_sets = [set(document) for document in self.tokens]
        self.name_sets = [set(tokenize(name)) for name in self.tools.name]
        self.bm25_ru = BM25Index(self.ru_tokens)
        self.bm25_bilingual = BM25Index(self.tokens)
        self.word_vectorizer = TfidfVectorizer(
            lowercase=False, token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2), sublinear_tf=True
        )
        self.word_matrix = self.word_vectorizer.fit_transform(
            [" ".join(document) for document in self.tokens]
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
        )
        self.char_matrix = self.char_vectorizer.fit_transform(
            [normalize_text(document) for document in bilingual]
        )

    def score_query(self, text: str) -> pd.DataFrame:
        """Return label-free tool features for one query, in stable tool_id order."""
        tokens = tokenize(text)
        query_terms = set(tokens)
        word_query = self.word_vectorizer.transform([" ".join(tokens)])
        char_query = self.char_vectorizer.transform([normalize_text(text)])
        return pd.DataFrame(
            {
                "tool_id": self.tools.tool_id,
                "bm25_ru": self.bm25_ru.score(tokens),
                "bm25_bilingual": self.bm25_bilingual.score(tokens),
                "tfidf_word": (self.word_matrix @ word_query.T).toarray().ravel(),
                "tfidf_char": (self.char_matrix @ char_query.T).toarray().ravel(),
                "query_coverage": [
                    len(query_terms & document) / max(len(query_terms), 1)
                    for document in self.token_sets
                ],
                "token_jaccard": [
                    len(query_terms & document) / max(len(query_terms | document), 1)
                    for document in self.token_sets
                ],
                "name_overlap": [
                    len(query_terms & name) / max(len(name), 1) for name in self.name_sets
                ],
                "document_length": np.log1p([len(document) for document in self.tokens]),
            }
        )

    def transform(self, queries: pd.DataFrame) -> pd.DataFrame:
        """Preserve query order and never fit vocabularies or inspect annotation columns."""
        _check_text(queries, ["query_id", "query_text"])
        if not queries.query_id.is_unique:
            raise ValueError("Duplicate query_id")
        frames = []
        for query in queries[["query_id", "query_text"]].itertuples(index=False):
            frame = self.score_query(query.query_text)
            frame.insert(0, "query_id", query.query_id)
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)


def _feature_matrix(pairs: pd.DataFrame) -> pd.DataFrame:
    missing = set(FEATURES) - set(pairs.columns)
    if missing:
        raise ValueError(f"Missing feature columns: {sorted(missing)}")
    if pairs.empty:
        raise ValueError("At least one query-tool pair is required")
    matrix = pairs.loc[:, FEATURES].astype(float)
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("Features must be finite")
    return matrix


def _labeled_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    _check_text(pairs, ["query_id", "tool_id"])
    if "relevance" not in pairs or not pairs.relevance.isin([0, 1, 2]).all():
        raise ValueError("Expected relevance grades 0, 1 or 2")
    if pairs.duplicated(["query_id", "tool_id"]).any():
        raise ValueError("Duplicate query-tool pair")
    _feature_matrix(pairs)
    return pairs.sort_values(["query_id", "tool_id"]).reset_index(drop=True)


class LogisticPointwise:
    """L2 logistic regression for relevance > 0; probabilities are ranking scores."""

    def __init__(self, C: float = 1.0, seed: int = SEED):
        self.C = C
        self.seed = seed
        self.estimator = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=C,
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=seed,
                    ),
                ),
            ]
        )

    def fit(self, pairs: pd.DataFrame) -> LogisticPointwise:
        ordered = _labeled_pairs(pairs)
        target = ordered.relevance.gt(0).astype(int)
        if target.nunique() != 2:
            raise ValueError("Pointwise training requires relevant and nonrelevant pairs")
        self.estimator.fit(_feature_matrix(ordered), target)
        return self

    def predict(self, pairs: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(_feature_matrix(pairs))[:, 1]

    @property
    def feature_weights_(self) -> np.ndarray:
        """Coefficients refer to standardized features in FEATURES order."""
        return self.estimator.named_steps["classifier"].coef_[0].copy()


class LambdaMARTRanker:
    """LambdaMART with deterministic CPU training and explicit query groups."""

    def __init__(self, params: dict | None = None, seed: int = SEED):
        self.params = {**DEFAULT_LAMBDAMART_PARAMS, **(params or {})}
        self.seed = seed
        self.estimator = LGBMRanker(
            objective="lambdarank",
            label_gain=[0, 1, 3],
            random_state=seed,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
            **self.params,
        )

    def fit(self, pairs: pd.DataFrame) -> LambdaMARTRanker:
        ordered = _labeled_pairs(pairs)
        if not ordered.groupby("query_id").relevance.nunique().gt(1).any():
            raise ValueError("Ranking training requires a query with different relevance grades")
        groups = ordered.groupby("query_id", sort=False).size().to_numpy()
        self.estimator.fit(_feature_matrix(ordered), ordered.relevance, group=groups)
        return self

    def predict(self, pairs: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict(_feature_matrix(pairs))

    @property
    def feature_importances_(self) -> np.ndarray:
        """Gain importance in FEATURES order."""
        return self.estimator.booster_.feature_importance(importance_type="gain")
