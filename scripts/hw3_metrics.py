"""Tool-level ranking and refusal evaluation; thresholds use validation labels only.

Ties keep incoming catalog order. Ranking quality excludes no-answer queries and uses
all catalog judgments for its denominator, including candidates removed by the gate.
MRR considers the full eligible ranking; MRR@3 also reflects the displayed Top-3.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

RANKING_METRICS = ["recall_at3", "precision_at3", "ndcg_at5", "mrr", "mrr_at3", "hit_at3"]
BINARY_METRICS = [
    "answerable_coverage",
    "correct_refusal",
    "false_refusal",
    "false_recommendation",
    "binary_accuracy",
]


def _validate_rows(
    rows: pd.DataFrame,
    *,
    score_col: str | None,
    support_col: str | None,
    expected_candidates: int,
) -> pd.DataFrame:
    required = {"query_id", "family_id", "split", "tool_id", "relevance"}
    required.update(column for column in [score_col, support_col] if column is not None)
    if not required <= set(rows.columns):
        raise ValueError(f"Missing evaluation columns: {sorted(required - set(rows.columns))}")
    if rows.empty:
        raise ValueError("Evaluation rows must not be empty")
    if not isinstance(expected_candidates, int) or expected_candidates <= 0:
        raise ValueError("expected_candidates must be a positive integer")
    data = rows.copy()
    for column in ["query_id", "family_id", "split", "tool_id"]:
        if data[column].isna().any() or data[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing evaluation identifier: {column}")
    if data.duplicated(["query_id", "tool_id"]).any():
        raise ValueError("Duplicate query/tool candidates")
    if not data.groupby("query_id")[["family_id", "split"]].nunique().eq(1).all().all():
        raise ValueError("Query metadata are inconsistent")
    if data.groupby("family_id").split.nunique().gt(1).any():
        raise ValueError("A family must not cross splits")
    for column in dict.fromkeys(["relevance", score_col, support_col]):
        if column is None:
            continue
        try:
            values = pd.to_numeric(data[column], errors="raise")
        except (ValueError, TypeError) as error:
            raise ValueError(f"Non-numeric evaluation values: {column}") from error
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite evaluation values: {column}")
        data[column] = values
    if not data.relevance.isin([0, 1, 2]).all():
        raise ValueError("Relevance must be 0, 1 or 2")
    if support_col is not None:
        if data[support_col].lt(0).any():
            raise ValueError("Lexical support scores must be nonnegative")
        if "has_lexical_match" in data:
            flags = data.has_lexical_match
            if not flags.isin([True, False]).all() or not flags.eq(data[support_col].gt(0)).all():
                raise ValueError("Lexical match flags disagree with support scores")
    catalog = set(data.loc[data.query_id.eq(data.query_id.iloc[0]), "tool_id"])
    sizes = data.groupby("query_id").size()
    if not sizes.eq(expected_candidates).all() or any(
        set(group.tool_id) != catalog for _, group in data.groupby("query_id", sort=False)
    ):
        raise ValueError("Every query must contain the same complete candidate catalog")
    answerability = data.assign(_positive=data.relevance.gt(0)).groupby("query_id")._positive.any()
    if "answerable" in data:
        declared = data.groupby("query_id").answerable
        if (
            not data.answerable.isin([True, False]).all()
            or declared.nunique().gt(1).any()
            or not declared.first().eq(answerability).all()
        ):
            raise ValueError("Answerable flags disagree with relevance judgments")
    families = data[["query_id", "family_id"]].drop_duplicates().set_index("query_id")
    if families.join(answerability).groupby("family_id")._positive.nunique().gt(1).any():
        raise ValueError("Answerability must be consistent within a scenario family")
    data["_input_order"] = np.arange(len(data))
    return data


def _mean_or_none(values: pd.Series) -> float | None:
    finite = values.dropna()
    return float(finite.mean()) if len(finite) else None


def _summarize(details: pd.DataFrame) -> dict[str, int | float | None]:
    summary: dict[str, int | float | None] = {
        "n_queries": int(len(details)),
        "n_families": int(details.family_id.nunique()),
        "n_answerable_queries": int(details.answerable.sum()),
        "n_no_answer_queries": int((~details.answerable).sum()),
        "n_answerable_families": int(details.loc[details.answerable, "family_id"].nunique()),
        "n_no_answer_families": int(details.loc[~details.answerable, "family_id"].nunique()),
        "n_refused_queries": int(details.refused.sum()),
        "n_zero_eligible_queries": int(details.eligible_candidates.eq(0).sum()),
    }
    if details.top_support_score.notna().any():
        summary["n_zero_support_queries"] = int(details.top_support_score.eq(0).sum())
    else:
        summary["n_zero_support_queries"] = None
    for metric in RANKING_METRICS + BINARY_METRICS:
        summary[f"query_{metric}"] = _mean_or_none(details[metric])
        summary[f"family_{metric}"] = _mean_or_none(details.groupby("family_id")[metric].mean())
    for level in ["query", "family"]:
        coverage = summary[f"{level}_answerable_coverage"]
        refusal = summary[f"{level}_correct_refusal"]
        summary[f"{level}_balanced_success"] = (
            0.5 * (coverage + refusal) if coverage is not None and refusal is not None else None
        )
    return summary


def evaluate_rankings(
    rows: pd.DataFrame,
    *,
    score_col: str = "score",
    support_col: str = "bm25_score",
    threshold: float | None = None,
    apply_gate: bool = False,
    expected_candidates: int = 18,
) -> tuple[pd.DataFrame, dict[str, int | float | None]]:
    """Evaluate raw or gated rankings with query and equally weighted family means.

    The gate admits a candidate only when its baseline lexical support is strictly
    positive and >= threshold. Learned ranking scores cannot override this gate.
    An empty eligible list is a refusal. `answerable_coverage` means a nonempty
    answer, not relevance; Top-3 hit/Recall/nDCG measure recommendation quality.
    Unavailable summary metrics are None (JSON-safe), never an invented perfect score.
    """
    if not apply_gate and threshold is not None:
        raise ValueError("A threshold requires apply_gate=True")
    tau = 0.0 if threshold is None else float(threshold)
    if not math.isfinite(tau) or tau < 0:
        raise ValueError("The threshold must be finite and nonnegative")
    data = _validate_rows(
        rows,
        score_col=score_col,
        support_col=support_col if apply_gate else None,
        expected_candidates=expected_candidates,
    )
    details = []
    for query_id, group in data.groupby("query_id", sort=False):
        eligible = group
        if apply_gate:
            eligible = group.loc[group[support_col].gt(0) & group[support_col].ge(tau)]
        ranked = eligible.sort_values(
            [score_col, "_input_order"], ascending=[False, True], kind="stable"
        )
        relevance = ranked.relevance.to_numpy(dtype=float)
        answerable = bool(group.relevance.gt(0).any())
        n_relevant = int(group.relevance.gt(0).sum())
        hit = int(np.count_nonzero(relevance[:3] > 0))
        positions = np.flatnonzero(relevance > 0) + 1
        refused = len(ranked) == 0
        if answerable:
            ideal = np.sort(group.relevance.to_numpy(dtype=float))[::-1][:5]
            ideal_dcg = float(np.sum((np.exp2(ideal) - 1) / np.log2(np.arange(len(ideal)) + 2)))
            top = relevance[:5]
            dcg = float(np.sum((np.exp2(top) - 1) / np.log2(np.arange(len(top)) + 2)))
            reciprocal = 1.0 / int(positions[0]) if len(positions) else 0.0
            ranking = {
                "recall_at3": hit / n_relevant,
                "precision_at3": hit / 3,
                "ndcg_at5": dcg / ideal_dcg,
                "mrr": reciprocal,
                "mrr_at3": reciprocal if hit else 0.0,
                "hit_at3": float(hit > 0),
            }
        else:
            ranking = {metric: float("nan") for metric in RANKING_METRICS}
        details.append(
            {
                "query_id": query_id,
                "family_id": group.family_id.iloc[0],
                "split": group.split.iloc[0],
                "answerable": answerable,
                "n_relevant": n_relevant,
                "eligible_candidates": int(len(ranked)),
                "returned_count": int(min(3, len(ranked))),
                "top3": "|".join(ranked.tool_id.head(3).astype(str)),
                "top5": "|".join(ranked.tool_id.head(5).astype(str)),
                "top_support_score": (
                    float(group[support_col].max()) if apply_gate else float("nan")
                ),
                "refused": refused,
                **ranking,
                "answerable_coverage": float(not refused) if answerable else float("nan"),
                "correct_refusal": float(refused) if not answerable else float("nan"),
                "false_refusal": float(refused) if answerable else float("nan"),
                "false_recommendation": float(not refused) if not answerable else float("nan"),
                "binary_accuracy": float((not refused) == answerable),
            }
        )
    per_query = pd.DataFrame(details)
    return per_query, _summarize(per_query)


def select_refusal_threshold(
    validation_rows: pd.DataFrame,
    *,
    support_col: str = "bm25_score",
    expected_candidates: int = 18,
) -> tuple[float, pd.DataFrame]:
    """Maximize family-balanced answerable coverage / correct no-answer refusal.

    This calibrates a binary answerability decision, not ranking relevance. Only
    validation rows are accepted, and both answerability groups must be present.
    Candidate cutoffs are zero and midpoints between distinct positive query maxima.
    A margin above the maximum adds a refuse-all option. Midpoints avoid thresholds
    one floating-point step from a score; nextafter is only a representability fallback.
    Equal optima choose the lowest tested cutoff, retaining more recommendations.
    """
    data = _validate_rows(
        validation_rows,
        score_col=None,
        support_col=support_col,
        expected_candidates=expected_candidates,
    )
    if set(data.split) != {"validation"}:
        raise ValueError("Refusal thresholds may be selected on validation rows only")
    answerability = data.groupby("query_id").relevance.max().gt(0)
    if answerability.nunique() != 2:
        raise ValueError("Threshold selection needs answerable and no-answer validation queries")
    maxima = data.groupby("query_id")[support_col].max()
    positives = sorted(set(float(value) for value in maxima.loc[maxima.gt(0)]))
    thresholds = [0.0]
    for left, right in zip(positives, positives[1:], strict=False):
        midpoint = left + (right - left) / 2
        if midpoint <= left:
            midpoint = float(np.nextafter(left, np.inf))
        thresholds.append(midpoint)
    if positives:
        maximum = positives[-1]
        cutoff = maximum + max(maximum * 1e-6, 1e-12)
        if not math.isfinite(cutoff) or cutoff <= maximum:
            with np.errstate(over="ignore"):
                cutoff = float(np.nextafter(maximum, np.inf))
        if not math.isfinite(cutoff):
            raise ValueError("Support scores are too large for a finite refusal threshold")
        thresholds.append(cutoff)
    baseline = data.assign(_threshold_score=data[support_col])
    trials = []
    for threshold in thresholds:
        _, summary = evaluate_rankings(
            baseline,
            score_col="_threshold_score",
            support_col=support_col,
            threshold=threshold,
            apply_gate=True,
            expected_candidates=expected_candidates,
        )
        trials.append(
            {
                "threshold": threshold,
                **{
                    key: summary[key]
                    for key in [
                        "family_answerable_coverage",
                        "family_correct_refusal",
                        "family_balanced_success",
                        "query_answerable_coverage",
                        "query_correct_refusal",
                        "query_balanced_success",
                        "n_refused_queries",
                    ]
                },
            }
        )
    table = pd.DataFrame(trials)
    optimum = float(table.family_balanced_success.max())
    selected = float(
        table.loc[table.family_balanced_success.ge(optimum - 1e-12), "threshold"].iloc[0]
    )
    table["selected"] = table.threshold.eq(selected)
    return selected, table
