"""Compare short and expanded RAG contexts on a fixed catalog's test split.

Without --model this measures context/retrieval diagnostics only. With --model, service
outputs (including fallback) and genuinely paired generated outputs are reported separately.
No model, threshold, or query selection is fitted to these test labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
SHORT = "retrieved_top3"
CONDITIONS = {
    18: {SHORT: {}, "all_18": {"all_catalog": True}},
    100: {SHORT: {}, "expanded_top10": {"expand_to_ten": True}},
}
STATES = ("not_requested", "no_context", "generated", "fallback")
TEST_IDS = {f"q{i:03d}" for i in [4, 5, 6, 10, 11, 12, 49, 50, 51]}


def _test_slice(
    root: Path, catalog_size: int, queries_path: str, labels_path: str
) -> tuple[list[dict[str, str]], dict[str, set[str]]]:
    from scripts.run_hw3 import load_inputs
    from scripts.run_hw3_100 import input_sha256, read_data

    if catalog_size == 18:
        _, queries, labels = load_inputs(root)
    else:
        _, queries, labels = read_data(root)
        config = json.loads((root / "reports/hw3_100/config.json").read_text(encoding="utf-8"))
        for path in (queries_path, labels_path):
            if input_sha256(root / path) != config["input_sha256"][path]:
                raise ValueError(f"Expanded test input differs from the offline benchmark: {path}")

    test = queries.loc[queries.split.eq("test")]
    if catalog_size == 18 and (len(test) != 9 or set(test.query_id) != TEST_IDS):
        raise ValueError("The comparison requires all nine frozen original test queries")
    if catalog_size == 100 and (len(test) != 60 or test.family_id.nunique() != 20):
        raise ValueError("The expanded comparison requires the full 60-query test split")
    positive = labels.loc[labels.relevance.gt(0)].groupby("query_id")["tool_id"].agg(set)
    gold = {query_id: positive.get(query_id, set()) for query_id in test.query_id}
    return test.to_dict("records"), gold


def _mean(values) -> float | None:
    values = list(values)
    return float(fmean(values)) if values else None


def _score(query: dict, tool_ids: list[str]) -> dict:
    relevant = set(query["gold_tool_ids"])
    hits = len(relevant.intersection(tool_ids))
    return {
        "family_id": query["family_id"],
        "gold_tool_ids": query["gold_tool_ids"],
        "n_relevant_returned": hits,
        "n_returned": len(tool_ids),
        "hit_at3": bool(hits),
        "recall_at3": hits / len(relevant) if relevant else None,
        "refused": not tool_ids,
    }


def _quality(rows: list[dict]) -> dict:
    answerable = [row for row in rows if row["gold_tool_ids"]]
    no_answer = [row for row in rows if not row["gold_tool_ids"]]
    return {
        "n_queries": len(rows),
        "n_families": len({row["family_id"] for row in rows}),
        "n_answerable": len(answerable),
        "n_no_answer": len(no_answer),
        "n_answerable_hits": sum(bool(row["hit_at3"]) for row in answerable),
        "n_correct_refusals": sum(bool(row["refused"]) for row in no_answer),
        "answerable_hit_at3": _mean(row["hit_at3"] for row in answerable),
        "answerable_recall_at3": _mean(row["recall_at3"] for row in answerable),
        "no_answer_accuracy": _mean(row["refused"] for row in no_answer),
    }


def _answer_quality(rows: list[dict]) -> dict:
    returned = sum(row["n_returned"] for row in rows)
    relevant = sum(row["n_relevant_returned"] for row in rows)
    return {
        **_quality(rows),
        "n_returned": returned,
        "n_relevant_returned": relevant,
        "returned_precision": relevant / returned if returned else None,
    }


def _sources(context: dict, include_text: bool) -> dict:
    result = {key: value for key, value in context.items() if key != "sources"}
    result["sources"] = []
    for source in context["sources"]:
        text = source["text"]
        item = (
            dict(source)
            if include_text
            else {key: value for key, value in source.items() if key != "text"}
        )
        item["text_chars"] = len(text)
        item["text_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        result["sources"].append(item)
    return result


def _check_contexts(short: dict, full: dict, catalog_size: int) -> None:
    from scripts.rag_demo import EXPANDED_CONTEXT_K, TOP_K

    if short["catalog_version"] != full["catalog_version"]:
        raise ValueError("The paired contexts use different catalog versions")
    short_ids = [source["tool_id"] for source in short["sources"]]
    full_ids = [source["tool_id"] for source in full["sources"]]
    if len(short_ids) > TOP_K or len(short_ids) != len(set(short_ids)):
        raise ValueError("Retrieved context must contain at most three distinct tools")
    if bool(short_ids) != bool(full_ids):
        raise ValueError("The two conditions did not apply the same refusal gate")
    if (
        full["sources"][: len(short_ids)] != short["sources"]
        or short["retrieved_tool_ids"] != full["retrieved_tool_ids"]
        or short["retrieved_tool_ids"] != short_ids
    ):
        raise ValueError("The wider context must preserve the identical retrieved prefix")
    if len(full_ids) != len(set(full_ids)):
        raise ValueError("The wider context must contain distinct tools")
    if catalog_size == 18 and full_ids and len(full_ids) != 18:
        raise ValueError("The all-tool condition must contain exactly one snippet for every tool")
    if catalog_size == 100 and len(full_ids) > EXPANDED_CONTEXT_K:
        raise ValueError("The wider condition can contain at most ten snippets")


def _check_answer(answer: dict, context: dict) -> None:
    state = answer.get("generation_state")
    if state not in STATES or answer.get("generation_used") != (state == "generated"):
        raise ValueError("Inconsistent generation state in a demo response")
    if answer["sources"] != context["sources"] or (state == "no_context") != (
        not context["sources"]
    ):
        raise ValueError("The answered context differs from the recorded context")
    recommendations = answer.get("recommendations")
    if not isinstance(recommendations, list):
        raise ValueError("A demo response must contain recommendations as a list")
    ids = [row["tool_id"] for row in recommendations]
    if len(ids) > 3 or len(ids) != len(set(ids)):
        raise ValueError("A demo response must contain at most three distinct recommendations")
    sources = {row["tool_id"] for row in context["sources"]}
    if not set(ids) <= sources:
        raise ValueError("A demo recommendation is absent from the actual context")
    if state == "fallback" and ids != context["retrieved_tool_ids"]:
        raise ValueError("A fallback must return the original retrieved shortlist")
    if answer.get("status") != ("ok" if ids else "no_answer"):
        raise ValueError("The response status disagrees with its recommendations")


def run_comparison(
    root: Path = ROOT,
    *,
    catalog_size: int = 18,
    model: str | None = None,
    timeout: float = 45,
    include_context: bool = False,
) -> dict:
    from scripts.rag_demo import RagDemo
    from scripts.rag_generation import OllamaGenerator

    if model is not None and not model.strip():
        raise ValueError("The requested model name must not be empty")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("The timeout must be a positive finite number")
    if catalog_size not in CONDITIONS:
        raise ValueError("The comparison requires catalog 18 or 100")
    conditions = CONDITIONS[catalog_size]
    wide = "all_18" if catalog_size == 18 else "expanded_top10"
    prefix = "data/processed/hw3_100_" if catalog_size == 100 else "data/processed/"
    queries_path, labels_path = prefix + "queries.csv", prefix + "relevance_labels.csv"
    queries, gold = _test_slice(root, catalog_size, queries_path, labels_path)
    demo = RagDemo(root=root, catalog_size=catalog_size)
    generator = OllamaGenerator(model, timeout=timeout) if model else None
    records = []
    for index, query in enumerate(queries):
        text, query_id = query["query_text"], query["query_id"]
        contexts = {name: demo.context(text, **options) for name, options in conditions.items()}
        _check_contexts(contexts[SHORT], contexts[wide], catalog_size)
        record = {
            "query_id": query_id,
            "family_id": query["family_id"],
            "query_text": text,
            "gold_tool_ids": sorted(gold[query_id]),
            "context_changed": contexts[SHORT]["sources"] != contexts[wide]["sources"],
            "contexts": {
                name: _sources(context, include_context) for name, context in contexts.items()
            },
            "answers": {},
            "observed_answer_seconds": {},
        }
        if generator is not None:
            order = list(conditions) if index % 2 == 0 else list(reversed(conditions))
            for name in order:
                started = time.perf_counter()
                answer = demo.answer(text, generator=generator, **conditions[name])
                record["observed_answer_seconds"][name] = time.perf_counter() - started
                _check_answer(answer, contexts[name])
                record["answers"][name] = {
                    key: value for key, value in answer.items() if key != "sources"
                }
        records.append(record)
    context_diagnostics, operational, generation_counts = {}, {}, {}
    paired = [
        row
        for row in records
        if model
        and all(row["answers"][name]["generation_state"] == "generated" for name in conditions)
    ]
    paired_quality = {}
    for name in conditions:
        context_rows = []
        for row in records:
            sources = row["contexts"][name]["sources"]
            ids = [source["tool_id"] for source in sources]
            context_rows.append(
                {
                    **_score(row, ids),
                    "snippets": len(ids),
                    "source_text_chars": sum(source["text_chars"] for source in sources),
                }
            )
        diagnostics = _quality(context_rows)
        diagnostics["n_answerable_context_hits"] = diagnostics["n_answerable_hits"]
        diagnostics["n_false_refusals"] = sum(
            row["refused"] and bool(row["gold_tool_ids"]) for row in context_rows
        )
        diagnostics["n_false_admissions"] = sum(
            not row["refused"] and not row["gold_tool_ids"] for row in context_rows
        )
        # A wider context measures candidate coverage; only final recommendations are Top-3.
        if name != SHORT:
            diagnostics["n_answerable_hits"] = None
            diagnostics["answerable_hit_at3"] = None
            diagnostics["answerable_recall_at3"] = None
        diagnostics.update(
            {
                "mean_snippets": _mean(row["snippets"] for row in context_rows),
                "mean_source_text_chars": _mean(row["source_text_chars"] for row in context_rows),
                "n_nonempty_contexts": sum(not row["refused"] for row in context_rows),
                "mean_snippets_nonempty": _mean(
                    row["snippets"] for row in context_rows if not row["refused"]
                ),
                "mean_source_text_chars_nonempty": _mean(
                    row["source_text_chars"] for row in context_rows if not row["refused"]
                ),
                "answerable_context_relevant_coverage": _mean(
                    row["recall_at3"] for row in context_rows if row["recall_at3"] is not None
                ),
            }
        )
        context_diagnostics[name] = diagnostics
        if generator is None:
            counts = Counter(
                "not_requested" if row["contexts"][name]["sources"] else "no_context"
                for row in records
            )
        else:
            counts = Counter(row["answers"][name]["generation_state"] for row in records)
            scored = {
                row["query_id"]: _score(
                    row, [item["tool_id"] for item in row["answers"][name]["recommendations"]]
                )
                for row in records
            }
            operational[name] = _answer_quality(list(scored.values()))
            paired_quality[name] = _answer_quality([scored[row["query_id"]] for row in paired])
        generation_counts[name] = {state: counts[state] for state in STATES}
    return {
        "schema_version": 1,
        "catalog_size": catalog_size,
        "catalog_version": demo.catalog_version,
        "slice": {
            "queries": queries_path,
            "split": "test",
            "judgments": labels_path,
            "query_ids": [q["query_id"] for q in queries],
            "n_queries": len(queries),
            "n_families": len({q["family_id"] for q in queries}),
        },
        "model": model,
        "timeout_seconds": timeout if model else None,
        "basis": (
            "paired_generated_outputs"
            if paired
            else "model_requested_without_generated_pairs"
            if model
            else "offline_context_diagnostics_only"
        ),
        "n_model_comparisons": len(paired),
        "implementation_sha256": {
            name: hashlib.sha256((root / "scripts" / name).read_bytes()).hexdigest()
            for name in ("evaluate_rag_demo.py", "rag_demo.py", "rag_generation.py")
        },
        "context_diagnostics": context_diagnostics,
        "n_queries_with_different_contexts": sum(row["context_changed"] for row in records),
        "generation_counts": generation_counts,
        "service_outputs_including_fallback": operational if model else None,
        "paired_generated": {
            "query_ids": [row["query_id"] for row in paired],
            "n_queries": len(paired),
            "n_queries_with_different_contexts": sum(row["context_changed"] for row in paired),
            "quality": paired_quality if paired else None,
        },
        "notes": [
            "Gold relevance is grade > 0 on the selected catalog's complete fixed test split.",
            (
                "Both contexts share the refusal gate and identical retrieved prefix; all 18 appends the remaining tools."
                if catalog_size == 18
                else "Both contexts share the refusal gate and identical retrieved prefix; the wider context appends lexically supported tools up to ten."
            ),
            "Context characters count source text only, not prompt tokens or cost.",
            "Only paired_generated compares model outputs; service metrics include refusal gating and fallback.",
            "Returned precision is the number of relevant recommendations divided by all emitted recommendations.",
            "Reason faithfulness requires manual assessment; identifier/link validation alone does not establish it.",
            "Paired calls alternate condition order; observed times are local observations, not a controlled latency benchmark.",
        ],
        "queries": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=int, choices=CONDITIONS, default=18)
    parser.add_argument(
        "--model", help="An already installed local Ollama model; omit for context diagnostics"
    )
    parser.add_argument(
        "--timeout", type=float, default=45, help="Per-request local model timeout in seconds"
    )
    parser.add_argument(
        "--include-context",
        action="store_true",
        help="Retain complete source snippets for manual review",
    )
    parser.add_argument(
        "--output", type=Path, help="Optional JSON file; default prints JSON to stdout"
    )
    args = parser.parse_args()
    try:
        report = run_comparison(
            catalog_size=args.catalog,
            model=args.model,
            timeout=args.timeout,
            include_context=args.include_context,
        )
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload, encoding="utf-8")
        else:
            print(payload, end="")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
