"""Run the frozen HW2 retrieval benchmark and optionally measure catalog scaling."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from scripts.build_dataset import check_outputs, expected_outputs
from scripts.hw3_metrics import evaluate_rankings, select_refusal_threshold
from scripts.hw3_rankers import (
    BM25Index,
    CatalogFeatures,
    LambdaMARTRanker,
    LogisticPointwise,
    tokenize,
)

ROOT = Path(__file__).resolve().parents[1]
TOOLS = "data/raw/tools.csv"
QUERIES = "data/processed/queries.csv"
JUDGMENTS = "data/processed/relevance_labels.csv"
EXTENSION = "data/raw/hw3_catalog_extension.csv"
SPLITS = ("train", "validation", "test")
EXPECTED = {"train": 33, "validation": 30, "test": 9}
EXPECTED_TOOLS = 18
BASELINE = "bm25_ru"
BASELINES = (BASELINE, "bm25_bilingual", "tfidf_char")
SEED = 42
N_FOLDS = 3
NUMERIC_METRICS = ["recall_at3", "precision_at3", "ndcg_at5", "mrr"]
PROFILES = {
    "logistic": {
        "c_0_1": {"C": 0.1},
        "c_1": {"C": 1.0},
    },
    "lambdamart": {
        "shallow": {
            "max_depth": 2,
            "num_leaves": 4,
            "n_estimators": 40,
            "min_child_samples": 12,
        },
        "medium": {
            "max_depth": 3,
            "num_leaves": 7,
            "n_estimators": 80,
            "min_child_samples": 9,
        },
    },
}


def load_inputs(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate the exact generated CSVs and the reviewed benchmark contract."""
    check_outputs(expected_outputs(root))
    tools = pd.read_csv(root / TOOLS, keep_default_na=False)
    queries = pd.read_csv(root / QUERIES, keep_default_na=False)
    labels = pd.read_csv(root / JUDGMENTS, keep_default_na=False, dtype=str)
    if len(tools) != EXPECTED_TOOLS or not tools.tool_id.is_unique:
        raise ValueError("Expected the frozen catalog of 18 distinct tools")
    if queries.split.value_counts().to_dict() != EXPECTED or not queries.query_id.is_unique:
        raise ValueError("Expected the frozen train/validation/test query split")
    if not queries.groupby("family_id").split.nunique().eq(1).all():
        raise ValueError("Query family crosses splits")
    if (
        not labels.review_status.eq("author_domain_expert").all()
        or not labels["reviewed_by_domain_expert"].eq("true").all()
    ):
        raise ValueError("All benchmark scenarios must be confirmed in the source data")
    labels = labels[["query_id", "tool_id", "relevance"]].astype({"relevance": int})
    return tools, queries, labels


def make_ranker(model: str, settings: dict) -> LogisticPointwise | LambdaMARTRanker:
    if model == "logistic":
        return LogisticPointwise(seed=SEED, **settings)
    if model == "lambdamart":
        return LambdaMARTRanker(params=settings, seed=SEED)
    raise ValueError(f"Unknown ranker: {model}")


def fit_rankers(train: pd.DataFrame) -> tuple[dict, dict, pd.DataFrame]:
    """Choose supervised hyperparameters on family folds in train, then refit there."""
    if set(train.split) != {"train"}:
        raise ValueError("Hyperparameter search accepts only the train split")
    folds = list(
        GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(
            train, groups=train.family_id
        )
    )
    results = []
    fitted, profiles = {}, {}
    for model, choices in PROFILES.items():
        for profile, settings in choices.items():
            for fold, (fit_index, hold_index) in enumerate(folds, start=1):
                fit_rows = train.iloc[fit_index]
                hold_rows = train.iloc[hold_index].copy()
                ranker = make_ranker(model, settings).fit(fit_rows)
                hold_rows["score"] = ranker.predict(hold_rows)
                _, summary = evaluate_rankings(hold_rows)
                results.append(
                    {
                        "model": model,
                        "profile": profile,
                        "fold": fold,
                        "fit_families": fit_rows.family_id.nunique(),
                        "held_families": hold_rows.family_id.nunique(),
                        "held_family_ids": "|".join(sorted(hold_rows.family_id.unique())),
                        "family_ndcg_at5": summary["family_ndcg_at5"],
                        "family_recall_at3": summary["family_recall_at3"],
                    }
                )

        model_cv = pd.DataFrame(results).query("model == @model")
        by_profile = model_cv.groupby("profile", sort=False)
        performance = by_profile[["family_ndcg_at5", "family_recall_at3"]].mean()
        # Folds differ in family count. Each family gets one vote across the OOF folds.
        for profile, fold_results in by_profile:
            for metric in ["family_ndcg_at5", "family_recall_at3"]:
                performance.loc[profile, metric] = np.average(
                    fold_results[metric], weights=fold_results.held_families
                )
        selected = max(
            choices,
            key=lambda profile: (
                round(performance.loc[profile, "family_ndcg_at5"], 12),
                round(performance.loc[profile, "family_recall_at3"], 12),
            ),
        )
        profiles[model] = {
            "name": selected,
            "params": choices[selected],
            "cv_family_ndcg_at5": float(performance.loc[selected, "family_ndcg_at5"]),
            "cv_family_recall_at3": float(performance.loc[selected, "family_recall_at3"]),
        }
        fitted[model] = make_ranker(model, choices[selected]).fit(train)

    cv = pd.DataFrame(results)
    cv["selected"] = [
        profile == profiles[model]["name"]
        for model, profile in zip(cv.model, cv.profile, strict=True)
    ]
    return fitted, profiles, cv


def score_models(rows: pd.DataFrame, fitted: dict) -> pd.DataFrame:
    scored = rows.copy()
    for model, ranker in fitted.items():
        scored[model] = ranker.predict(rows)
    return scored


def evaluate_split(rows: pd.DataFrame, tau: float) -> tuple[list[dict], list[pd.DataFrame]]:
    split = str(rows.split.iloc[0])
    metrics, per_query = [], []
    for model in (*BASELINES, *PROFILES):
        for mode in ("raw", "served"):
            options = {"support_col": BASELINE, "threshold": tau, "apply_gate": True}
            details, result = evaluate_rankings(
                rows, score_col=model, **(options if mode == "served" else {})
            )
            metrics.append({"model": model, "split": split, "mode": mode, **result})
            per_query.append(details.assign(model=model, mode=mode))
    return metrics, per_query


def confirms_improvement(metrics: list[dict], split: str) -> bool:
    """The single primary challenger must clear the same rule on both held sets."""
    table = pd.DataFrame(metrics).query("split == @split").set_index(["model", "mode"])
    base = table.loc[(BASELINE, "raw")]
    challenger = table.loc[("lambdamart", "raw")]
    eps = 1e-12
    if challenger.family_ndcg_at5 <= base.family_ndcg_at5 + eps:
        return False
    if challenger.family_recall_at3 + eps < base.family_recall_at3:
        return False
    for metric in ["family_ndcg_at5", "family_recall_at3"]:
        if (
            table.loc[("lambdamart", "served"), metric] + eps
            < table.loc[(BASELINE, "served"), metric]
        ):
            return False
    return True


def candidate_recall(rows: pd.DataFrame) -> pd.DataFrame:
    """How many judged relevant tools survive a BM25 shortlist before reranking?"""
    top = rows.sort_values(["query_id", BASELINE, "tool_id"], ascending=[True, False, True])
    positive = top.relevance.gt(0)
    totals = positive.groupby(top.query_id).sum()
    answerable = totals[totals.gt(0)]
    query_info = top.drop_duplicates("query_id").set_index("query_id")
    output = []
    for k in (3, 5, 10, EXPECTED_TOOLS):
        selected = top.groupby("query_id", sort=False).head(k)
        hits = selected.relevance.gt(0).groupby(selected.query_id).sum()
        per_query = (
            query_info[["split", "family_id"]]
            .loc[answerable.index]
            .assign(recall=hits.reindex(answerable.index, fill_value=0) / answerable)
        )
        for split in SPLITS:
            part = per_query.loc[per_query.split.eq(split)]
            by_family = part.groupby("family_id").recall.mean()
            output.append(
                {
                    "split": split,
                    "k": k,
                    "answerable_queries": len(part),
                    "answerable_families": len(by_family),
                    "query_candidate_recall": part.recall.mean(),
                    "family_candidate_recall": by_family.mean(),
                }
            )
    return pd.DataFrame(output)


def benchmark_catalogs(tools: pd.DataFrame, queries: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Measure BM25 on identical query texts at both catalog sizes."""
    extra = pd.read_csv(root / EXTENSION, keep_default_na=False)
    if list(extra.columns) != list(tools.columns):
        raise ValueError("Expansion must use the public catalog schema")
    large = pd.concat([tools, extra], ignore_index=True)
    if len(large) != 100 or not large.tool_id.is_unique or not large.name.is_unique:
        raise ValueError("Expected 100 distinct tool cards")
    if large[["name", "description_ru", "description_en", "source_url"]].eq("").any().any():
        raise ValueError("Catalog descriptions and public URLs must be present")
    workload = queries.query_text.tolist()

    def top_three(index: BM25Index, query: str) -> np.ndarray:
        return np.argsort(-index.score(tokenize(query)), kind="stable")[:3]

    summaries = []
    for catalog in (tools, large):
        start = perf_counter()
        ordered = catalog.sort_values("tool_id")
        index = BM25Index([tokenize(text) for text in ordered.name + " " + ordered.description_ru])
        build_ms = 1000 * (perf_counter() - start)

        for query in workload[:5]:
            top_three(index, query)
        durations = []
        for _ in range(3):
            for query in workload:
                start = perf_counter()
                top_three(index, query)
                durations.append(1000 * (perf_counter() - start))
        summaries.append(
            {
                "tools": len(catalog),
                "queries": len(queries),
                "measurements": len(durations),
                "index_build_ms": build_ms,
                "p50_ms": float(np.median(durations)),
                "p95_ms": float(np.quantile(durations, 0.95)),
            }
        )
    return pd.DataFrame(summaries)


def run_experiment(root: Path = ROOT, *, benchmark_scale: bool = False) -> dict:
    tools, queries, labels = load_inputs(root)
    features = CatalogFeatures(tools).transform(queries)
    pairs = (
        features.merge(queries, on="query_id", validate="many_to_one")
        .merge(labels, on=["query_id", "tool_id"], validate="one_to_one")
        .sort_values(["query_id", "tool_id"], kind="stable")
        .reset_index(drop=True)
    )
    if len(pairs) != len(queries) * EXPECTED_TOOLS:
        raise ValueError("Feature and label join must cover the complete matrix")

    train = pairs.loc[pairs.split.eq("train")]
    validation = pairs.loc[pairs.split.eq("validation")]
    fitted, profiles, cv = fit_rankers(train)

    # Freeze every learned parameter and the common support gate before test scoring.
    tau, thresholds = select_refusal_threshold(validation, support_col=BASELINE)
    val_metrics, val_details = evaluate_split(score_models(validation, fitted), tau)
    val_promoted = confirms_improvement(val_metrics, "validation")
    train_metrics, train_details = evaluate_split(score_models(train, fitted), tau)
    test = pairs.loc[pairs.split.eq("test")]
    test_metrics, test_details = evaluate_split(score_models(test, fitted), tau)
    test_confirmation = confirms_improvement(test_metrics, "test") if val_promoted else None
    pilot_model = "lambdamart" if val_promoted and test_confirmation else BASELINE

    all_metrics = pd.DataFrame(train_metrics + val_metrics + test_metrics)
    details = pd.concat(train_details + val_details + test_details, ignore_index=True)
    family = details.groupby(["model", "mode", "split", "family_id"], as_index=False).agg(
        queries=("query_id", "size"),
        answerable=("answerable", "first"),
        refused_queries=("refused", "sum"),
        **{metric: (metric, "mean") for metric in NUMERIC_METRICS},
    )
    errors = details.loc[details.split.eq("test")].merge(
        queries[["query_id", "query_text", "category"]], on="query_id", validate="many_to_one"
    )
    labeled_tools = (
        labels.loc[labels.relevance.gt(0)]
        .assign(graded=lambda r: r.tool_id + ":" + r.relevance.astype(str))
        .groupby("query_id")
        .graded.agg("|".join)
    )
    errors["relevant_tools"] = errors.query_id.map(labeled_tools).fillna("")
    raw_no_answer = errors["mode"].eq("raw") & ~errors.answerable
    errors["error"] = np.select(
        [
            raw_no_answer,
            ~errors.answerable & ~errors.refused,
            errors.answerable & errors.refused,
            errors.answerable & errors.recall_at3.eq(0),
            errors.answerable & errors.recall_at3.lt(1),
            errors.answerable & errors.ndcg_at5.lt(1 - 1e-12),
        ],
        [
            "no_answer_raw_excluded",
            "false_recommendation",
            "false_refusal",
            "missed_all_top3",
            "missed_some_top3",
            "suboptimal_order",
        ],
        default="",
    )
    booster = fitted["lambdamart"].estimator.booster_
    importance = pd.DataFrame(
        {
            "feature": booster.feature_name(),
            "gain": booster.feature_importance(importance_type="gain"),
            "split_count": booster.feature_importance(importance_type="split"),
        }
    ).sort_values(["gain", "feature"], ascending=[False, True])

    refusal_cols = [
        c
        for c in all_metrics.columns
        if c in {"model", "split"}
        or any(s in c for s in ("coverage", "refusal", "balanced", "answerable", "recommendation"))
        or c in {"n_no_answer_queries", "n_no_answer_families", "n_zero_eligible_queries"}
    ]
    refusal = all_metrics.loc[all_metrics["mode"].eq("served"), refusal_cols].reset_index(drop=True)
    result = {
        "metrics": all_metrics,
        "refusal": refusal,
        "candidate_recall": candidate_recall(pairs),
        "errors": errors,
        "cv": cv,
        "thresholds": thresholds,
        "feature_importance": importance,
        "family": family,
        "config": {
            "baseline": BASELINE,
            "challenger": "lambdamart",
            "tau": float(tau),
            "candidate_k": EXPECTED_TOOLS,
            "served_k": 3,
            "seed": SEED,
            "cv_folds": N_FOLDS,
            "validation_promotion": val_promoted,
            "test_confirmation": test_confirmation,
            "pilot_candidate": pilot_model,
            "profiles": profiles,
            "counts": {
                "tools": len(tools),
                "queries": len(queries),
                "judgments": len(labels),
                "queries_by_split": EXPECTED,
                "families_by_split": queries.groupby("split").family_id.nunique().to_dict(),
            },
            "input_sha256": {
                path: hashlib.sha256((root / path).read_bytes()).hexdigest()
                for path in (TOOLS, QUERIES, JUDGMENTS)
            },
            "dependencies": {
                name: version(name)
                for name in ("lightgbm", "nltk", "numpy", "pandas", "scikit-learn", "scipy")
            },
        },
    }
    if benchmark_scale:
        result["scale"] = benchmark_catalogs(tools, queries, root)
    return result


def write_reports(result: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    config = result["config"]
    (directory / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for name, table in result.items():
        if name not in {"config", "scale"}:
            table.to_csv(directory / f"{name}.csv", index=False, float_format="%.10g")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/hw3")
    parser.add_argument(
        "--benchmark-scale",
        action="store_true",
        help="also print local latency for 18 and 100 tool cards",
    )
    args = parser.parse_args()
    result = run_experiment(benchmark_scale=args.benchmark_scale)
    write_reports(result, args.output)
    print(
        result["metrics"][
            ["model", "split", "mode", "family_recall_at3", "family_ndcg_at5", "family_mrr"]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(f"Validation tau: {result['config']['tau']:.6g}")
    print(f"Pilot candidate: {result['config']['pilot_candidate']}")
    if args.benchmark_scale:
        print("\nSerial local BM25 scale measurement (tokenization + scoring + top-3 sort):")
        print(result["scale"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
