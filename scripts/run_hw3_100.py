"""Evaluate card, source-document and learned rankings on the expanded catalog."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker

from scripts import build_hw3_100
from scripts.hw3_metrics import evaluate_rankings, select_refusal_threshold
from scripts.hw3_rankers import FEATURES, BM25Index, CatalogFeatures, tokenize

ROOT = Path(__file__).resolve().parents[1]
CATALOG_SIZE = 100
CARD_BASELINE = "bm25_ru"
HYBRID = "bm25_hybrid"
SUPPORT = "lexical_support"
MANIFESTS = ("data/raw/documents_manifest.csv", "data/raw/hw3_documents_manifest.csv")
SPLITS = ("train", "validation", "test")
MODELS = (CARD_BASELINE, "bm25_document", HYBRID, "lambdamart_cards", "lambdamart_hybrid")
DOC_FEATURES = ("bm25_document", HYBRID)
RRF_K = 60
CARD_WEIGHT = 0.65
DOC_SUPPORT_WEIGHT = 0.25
CHUNK_SIZE = 128
CHUNK_STRIDE = 96
MAX_CHUNKS = 16
RANKER_PARAMS = {
    "objective": "lambdarank",
    "label_gain": [0, 1, 3],
    "random_state": 42,
    "n_jobs": 1,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
    "max_depth": 3,
    "num_leaves": 7,
    "n_estimators": 70,
    "learning_rate": 0.05,
    "min_child_samples": 24,
    "reg_lambda": 1.0,
    "lambdarank_truncation_level": 6,
}


def input_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class SourceDocument:
    content: str
    source_url: str


def read_source_documents(
    root: Path, tool_ids: list[str], manifests: tuple[str, ...] = MANIFESTS
) -> dict[str, SourceDocument]:
    """Bind the document index to the local bytes and the versioned manifests."""
    sources = {}
    for manifest_path in manifests:
        manifest = pd.read_csv(root / manifest_path, dtype=str, keep_default_na=False)
        documents = manifest.loc[manifest.artifact_type.eq("document")]
        for row in documents.itertuples(index=False):
            if row.tool_id in sources:
                raise ValueError(f"Duplicate primary document: {row.tool_id}")
            path = (root / row.local_path).resolve()
            if not path.is_relative_to((root / "data/raw").resolve()):
                raise ValueError(f"Document path is outside the data directory: {row.local_path}")
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != row.sha256:
                raise ValueError(f"Source hash mismatch: {row.local_path}")
            if len(payload) != int(row.size_bytes):
                raise ValueError(f"Source byte count mismatch: {row.local_path}")
            sources[row.tool_id] = SourceDocument(
                payload.decode("utf-8-sig"), getattr(row, "source_url", "")
            )
    if set(sources) != set(tool_ids):
        raise ValueError("Expected one indexed source per catalog tool")
    return sources


def read_sources(root: Path, tool_ids: list[str]) -> dict[str, str]:
    return {
        tool_id: source.content for tool_id, source in read_source_documents(root, tool_ids).items()
    }


def prepare_chunks(content: str) -> list[list[str]]:
    # Keep headings and commands. Remove targets and badges, which add repository-name noise.
    content = re.sub(r"!\[[^]]*\]\([^)]*\)", " ", content)
    content = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", content)
    content = re.sub(r"https?://[^\s)>]+", " ", content)
    words = tokenize(content)
    if not words:
        raise ValueError("Document has no searchable terms")
    starts = range(0, max(1, len(words) - CHUNK_SIZE + CHUNK_STRIDE), CHUNK_STRIDE)
    if len(starts) > MAX_CHUNKS:
        # Keep coverage across a long file without giving it unlimited retrieval chances.
        starts = [starts[i] for i in np.linspace(0, len(starts) - 1, MAX_CHUNKS, dtype=int)]
    return [words[start : start + CHUNK_SIZE] for start in starts]


class DocumentIndex:
    def __init__(self, tool_ids: list[str], sources: dict[str, str]):
        self.tool_ids = sorted(tool_ids)
        chunks, owners = [], []
        self.chunk_counts = {}
        for i, tool_id in enumerate(self.tool_ids):
            passages = prepare_chunks(sources[tool_id])
            self.chunk_counts[tool_id] = len(passages)
            chunks.extend(passages)
            owners.extend([i] * len(passages))
        self.owners = np.asarray(owners)
        self.index = BM25Index(chunks)

    def score_query(self, query_text: str) -> np.ndarray:
        scores = np.zeros(len(self.tool_ids))
        np.maximum.at(scores, self.owners, self.index.score(tokenize(query_text)))
        return scores


def reciprocal_signal(scores: pd.Series) -> pd.Series:
    ranks = scores.rank(method="min", ascending=False)
    return ((RRF_K + 1) / (RRF_K + ranks)).where(scores.gt(0), 0.0)


def read_data(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    build_hw3_100.check_outputs(build_hw3_100.expected_outputs(root))
    data = root / "data/processed"
    tools = pd.read_csv(data / "hw3_100_tools.csv", keep_default_na=False)
    queries = pd.read_csv(data / "hw3_100_queries.csv", keep_default_na=False)
    labels = pd.read_csv(
        data / "hw3_100_relevance_labels.csv", usecols=["query_id", "tool_id", "relevance"]
    )
    return tools, queries, labels


def features_with_sources(
    tools: pd.DataFrame, queries: pd.DataFrame, source_index: DocumentIndex
) -> pd.DataFrame:
    cards = CatalogFeatures(tools).transform(queries)
    documents = pd.DataFrame(
        np.stack([source_index.score_query(text) for text in queries.query_text]),
        index=queries.query_id,
        columns=source_index.tool_ids,
    ).rename_axis(columns="tool_id")
    doc_scores = documents.stack().rename("bm25_document").reset_index()
    features = cards.merge(doc_scores, on=["query_id", "tool_id"], validate="one_to_one")
    groups = features.groupby("query_id", sort=False)
    features[HYBRID] = CARD_WEIGHT * groups[CARD_BASELINE].transform(reciprocal_signal) + (
        1 - CARD_WEIGHT
    ) * groups["bm25_document"].transform(reciprocal_signal)
    features[SUPPORT] = features[CARD_BASELINE] + DOC_SUPPORT_WEIGHT * features["bm25_document"]
    return features


def fit_and_score(train: pd.DataFrame, pairs: pd.DataFrame, *, documents: bool) -> np.ndarray:
    if set(train.split) != {"train"}:
        raise ValueError("Ranker training accepts only the train split")
    columns = [*FEATURES, *DOC_FEATURES] if documents else list(FEATURES)
    ordered = train.sort_values(["query_id", "tool_id"], kind="stable")
    groups = ordered.groupby("query_id", sort=False).size().to_numpy()
    ranker = LGBMRanker(**RANKER_PARAMS)
    ranker.fit(ordered[columns], ordered.relevance, group=groups)
    return ranker.predict(pairs[columns])


def select_challenger(metric_rows: list[dict], split: str) -> bool:
    table = pd.DataFrame(metric_rows).query("split == @split").set_index(["model", "mode"])
    challenger, baseline = "lambdamart_hybrid", CARD_BASELINE
    eps = 1e-12
    before = table.loc[(baseline, "raw")]
    after = table.loc[(challenger, "raw")]
    return bool(
        after.family_ndcg_at5 > before.family_ndcg_at5 + eps
        and after.family_recall_at3 + eps >= before.family_recall_at3
        and all(
            table.loc[(challenger, "served"), metric] + eps
            >= table.loc[(baseline, "served"), metric]
            for metric in ("family_ndcg_at5", "family_recall_at3")
        )
    )


def run_experiment(root: Path = ROOT) -> dict:
    tools, queries, labels = read_data(root)
    tool_ids = tools.tool_id.tolist()
    index = DocumentIndex(tool_ids, read_sources(root, tool_ids))
    matrix = (
        features_with_sources(tools, queries, index)
        .merge(
            queries[["query_id", "family_id", "split", "query_text"]],
            on="query_id",
            validate="many_to_one",
        )
        .merge(labels, on=["query_id", "tool_id"], validate="one_to_one")
        .sort_values(["query_id", "tool_id"], kind="stable")
        .reset_index(drop=True)
    )
    expected_rows = len(queries) * CATALOG_SIZE
    if len(matrix) != expected_rows:
        raise ValueError(f"Joined {len(matrix)} pairs, expected {expected_rows}")
    train = matrix.loc[matrix.split.eq("train")]
    val = matrix.loc[matrix.split.eq("validation")]
    tau, thresholds = select_refusal_threshold(
        val, support_col=SUPPORT, expected_candidates=CATALOG_SIZE
    )
    for model, documents in [("lambdamart_cards", False), ("lambdamart_hybrid", True)]:
        matrix[model] = fit_and_score(train, matrix, documents=documents)

    metrics, detail = [], []
    for split in ("validation", "test", "train"):
        part = matrix.loc[matrix.split.eq(split)]
        for model in MODELS:
            for mode in ("raw", "served"):
                gated = mode == "served"
                per_query, summary = evaluate_rankings(
                    part,
                    score_col=model,
                    support_col=SUPPORT,
                    threshold=tau if gated else None,
                    apply_gate=gated,
                    expected_candidates=CATALOG_SIZE,
                )
                metrics.append({"model": model, "split": split, "mode": mode, **summary})
                if split in {"validation", "test"} and mode == "served":
                    detail.append(per_query.assign(model=model))

    # The single supervised challenger is declared before scoring either held split.
    val_pass = select_challenger(metrics, "validation")
    test_pass = select_challenger(metrics, "test") if val_pass else None
    comparisons = pd.concat(detail, ignore_index=True)
    comparisons = comparisons.merge(
        queries[["query_id", "query_text"]], on="query_id", validate="many_to_one"
    )
    positives = (
        labels.loc[labels.relevance.gt(0)]
        .assign(graded=lambda r: r.tool_id + ":" + r.relevance.astype(str))
        .groupby("query_id")
        .graded.agg("|".join)
    )
    comparisons["relevant_tools"] = comparisons.query_id.map(positives).fillna("")
    stats = pd.DataFrame(metrics)
    support = stats.loc[stats.model.eq(CARD_BASELINE) & stats["mode"].eq("served")]
    dataset = support[
        [
            "split",
            "n_queries",
            "n_families",
            "n_answerable_queries",
            "n_no_answer_queries",
            "n_answerable_families",
            "n_no_answer_families",
        ]
    ]
    config = {
        "catalog_size": CATALOG_SIZE,
        "pair_count": len(matrix),
        "splits": dataset.set_index("split").to_dict(orient="index"),
        "threshold": float(tau),
        "support": {"column": SUPPORT, "document_weight": DOC_SUPPORT_WEIGHT},
        "candidate_k": CATALOG_SIZE,
        "response_k": 3,
        "documents": {
            "sources": len(index.tool_ids),
            "chunks": int(sum(index.chunk_counts.values())),
            "chunk_tokens": CHUNK_SIZE,
            "stride": CHUNK_STRIDE,
            "max_chunks_per_tool": MAX_CHUNKS,
        },
        "fusion": {"k": RRF_K, "card_weight": CARD_WEIGHT},
        "ranker_parameters": RANKER_PARAMS,
        "validation_promotion": val_pass,
        "test_confirmation": test_pass,
        "offline_preference": "lambdamart_hybrid" if val_pass and test_pass else CARD_BASELINE,
        "relevance_review": build_hw3_100.REVIEW_STATUS,
        "input_sha256": {
            path: input_sha256(root / path)
            for path in (
                "data/processed/hw3_100_tools.csv",
                "data/processed/hw3_100_queries.csv",
                "data/processed/hw3_100_relevance_labels.csv",
                str(build_hw3_100.REVIEW_PATH),
                *MANIFESTS,
            )
        },
    }
    return {
        "metrics": stats,
        "thresholds": thresholds,
        "served_queries": comparisons,
        "config": config,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/hw3_100")
    args = parser.parse_args()
    result = run_experiment()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("metrics", "thresholds", "served_queries"):
        result[name].to_csv(args.output / f"{name}.csv", index=False, float_format="%.10g")
    config = result["config"]
    (args.output / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    table = result["metrics"].loc[
        result["metrics"].split.ne("train"),
        ["model", "split", "mode", "family_recall_at3", "family_ndcg_at5"],
    ]
    print(table.round(4).to_string(index=False))
    print(f"Validation tau: {config['threshold']:.6g}")
    print(f"Expanded benchmark preference: {config['offline_preference']}")


if __name__ == "__main__":
    main()
