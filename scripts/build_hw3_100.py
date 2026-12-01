"""Build the separate 100-tool benchmark without modifying the HW2 dataset.

Each scenario supplies grades 2 (direct), 1 (genuine partial), and evidence URLs.
Unlisted tools are excluded under the documented scope of the family review.
Original query IDs, texts and splits are frozen. Changes to inherited judgments in
the 100-tool dataset require explicit evidence in the audit ledger.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
TOOL_FIELDS = [
    "tool_id",
    "name",
    "category",
    "description_ru",
    "description_en",
    "source_url",
    "source_type",
]
SCENARIO_FIELDS = [
    "family_id",
    "split",
    "category",
    "query_1",
    "query_2",
    "query_3",
    "relevance_2",
    "relevance_1",
    "evidence",
    "rationale",
    "annotation_origin",
    "review_status",
]
QUERY_FIELDS = ["query_id", "family_id", "category", "split", "query_text", "origin"]
LABEL_FIELDS = [
    "query_id",
    "tool_id",
    "relevance",
    "annotation_method",
    "annotation_origin",
    "review_status",
    "independently_reviewed",
    "evidence_url",
]
CATALOG_PATH = Path("data/processed/hw3_100_tools.csv")
QUERIES_PATH = Path("data/processed/hw3_100_queries.csv")
LABELS_PATH = Path("data/processed/hw3_100_relevance_labels.csv")
REVIEW_PATH = Path("data/raw/hw3_100_label_review.json")
ANNOTATION_ORIGIN = "expanded_catalog_mapping"
REVIEW_STATUS = "source_reviewed_v1"


def read_csv(path: Path, fields: list[str] | None = None) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if fields is not None and reader.fieldnames != fields:
            raise ValueError(f"Unexpected CSV schema: {path}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Malformed CSV row: {path}")
    return rows


def render_csv(fields: list[str], rows: list[dict[str, object]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme == "https" and bool(parsed.netloc) and parsed.username is None


def _normalized_query(value: str) -> str:
    return " ".join(re.findall(r"\w+", value.casefold().replace("ё", "е")))


def _fields(row: dict, expected: list[str], kind: str) -> None:
    if set(row) != set(expected) or any(not isinstance(row[key], str) for key in expected):
        raise ValueError(f"Unexpected {kind} fields or missing values")


def _catalog(
    tools: list[dict[str, str]], extension: list[dict[str, str]], size: int
) -> list[dict[str, str]]:
    catalog = tools + extension
    if not tools or not extension or len(catalog) != size:
        raise ValueError(f"Expected a nonempty legacy catalog and extension, totaling {size} tools")
    ids, names = set(), set()
    for tool in catalog:
        _fields(tool, TOOL_FIELDS, "tool")
        if any(not value.strip() for value in tool.values()):
            raise ValueError("Tool fields must not be empty")
        tool_id, name = tool["tool_id"], tool["name"].casefold().strip()
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", tool_id) or tool_id in ids or name in names:
            raise ValueError(f"Duplicate or invalid catalog tool: {tool_id}")
        if not _url(tool["source_url"]):
            raise ValueError(f"A tool needs a public HTTPS source URL: {tool_id}")
        ids.add(tool_id)
        names.add(name)
    return catalog


def _grades(scenario: dict[str, str], tool_ids: set[str]) -> tuple[dict[str, int], dict[str, str]]:
    grades = {}
    for grade in [2, 1]:
        text = scenario[f"relevance_{grade}"]
        parts = text.split(";") if text else []
        if len(parts) != len(set(parts)) or any(not part or part != part.strip() for part in parts):
            raise ValueError(f"Duplicate or malformed relevance IDs: {scenario['family_id']}")
        for tool_id in parts:
            if tool_id not in tool_ids or tool_id in grades:
                raise ValueError(
                    f"Unknown tool or conflicting grade: {scenario['family_id']}/{tool_id}"
                )
            grades[tool_id] = grade
    try:
        evidence = json.loads(scenario["evidence"])
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid evidence JSON: {scenario['family_id']}") from error
    if not isinstance(evidence, dict) or set(evidence) != set(grades):
        raise ValueError(
            f"Evidence must cover exactly the positive tool IDs: {scenario['family_id']}"
        )
    if any(not isinstance(value, str) or not _url(value) for value in evidence.values()):
        raise ValueError(
            f"Evidence must contain primary HTTPS URL strings: {scenario['family_id']}"
        )
    return grades, evidence


def read_label_review(
    root: Path, scenarios: list[dict[str, str]], tool_ids: set[str]
) -> dict[str, dict[str, list[int]]]:
    """Validate audit coverage, source references and the current value of each change."""
    records = json.loads((root / REVIEW_PATH).read_text(encoding="utf-8"))
    families = {row["family_id"]: row for row in scenarios}
    if not isinstance(records, list) or len(records) != len(families):
        raise ValueError("The audit must cover each expanded scenario family")
    reviewed = {}
    fields = {"family_id", "checked_tools", "evidence", "grade_changes", "rationale"}
    for record in records:
        if not isinstance(record, dict) or set(record) != fields:
            raise ValueError("Unexpected review ledger fields")
        family = record["family_id"]
        if not isinstance(family, str) or family not in families or family in reviewed:
            raise ValueError(f"Unknown or duplicate reviewed family: {family}")
        checked = record["checked_tools"]
        if (
            not isinstance(checked, list)
            or any(not isinstance(tool_id, str) or tool_id not in tool_ids for tool_id in checked)
            or len(checked) != len(set(checked))
        ):
            raise ValueError(f"Invalid reviewed tools: {family}")
        grades, _ = _grades(families[family], tool_ids)
        if not set(grades) <= set(checked):
            raise ValueError(f"Review must cover all positive grades: {family}")
        rationale = record["rationale"]
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError(f"Missing review rationale: {family}")
        evidence = record["evidence"]
        if not isinstance(evidence, dict) or not set(evidence) <= set(checked):
            raise ValueError(f"Invalid review evidence keys: {family}")
        for value in evidence.values():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Missing review source: {family}")
            if _url(value):
                continue
            path = (root / value.split(":", 1)[0]).resolve()
            if not path.is_relative_to((root / "data/raw").resolve()) or not path.is_file():
                raise ValueError(f"Missing or invalid local review source: {family}/{value}")
        changes = record["grade_changes"]
        if not isinstance(changes, dict) or not set(changes) <= set(evidence):
            raise ValueError(f"Every grade change needs review evidence: {family}")
        for tool_id, change in changes.items():
            if (
                not isinstance(change, list)
                or len(change) != 2
                or any(type(grade) is not int or grade not in (0, 1, 2) for grade in change)
                or change[0] == change[1]
                or change[1] != grades.get(tool_id, 0)
            ):
                raise ValueError(f"Grade change disagrees with scenario: {family}/{tool_id}")
        reviewed[family] = changes
    return reviewed


def build_dataset(
    tools: list[dict[str, str]],
    extension: list[dict[str, str]],
    scenarios: list[dict[str, str]],
    frozen_queries: list[dict[str, str]],
    frozen_labels: list[dict[str, str]],
    *,
    expected_catalog_size: int = 100,
    reviewed_changes: dict[str, dict[str, list[int]]] | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Expand complete query/tool judgments with fixed legacy rows and explicit provenance."""
    catalog = _catalog(tools, extension, expected_catalog_size)
    tool_ids = {row["tool_id"] for row in catalog}
    legacy_tools = {row["tool_id"] for row in tools}
    extension_tools = tool_ids - legacy_tools
    if not frozen_queries or not scenarios:
        raise ValueError("Legacy queries and scenario annotations must not be empty")
    frozen_by_family = defaultdict(list)
    frozen_ids, max_id = set(), 0
    for query in frozen_queries:
        _fields(query, QUERY_FIELDS, "frozen query")
        query_id = query["query_id"]
        if not re.fullmatch(r"q[0-9]+", query_id) or query_id in frozen_ids:
            raise ValueError("Legacy query IDs must be unique q-prefixed numbers")
        frozen_ids.add(query_id)
        max_id = max(max_id, int(query_id[1:]))
        frozen_by_family[query["family_id"]].append(query)
    if any(len(group) != 3 for group in frozen_by_family.values()):
        raise ValueError("Every legacy family must contain three queries")
    prefix = [row["family_id"] for row in scenarios[: len(frozen_by_family)]]
    if prefix != list(frozen_by_family):
        raise ValueError("Frozen scenario families must come first in original query order")
    legacy_grades = {}
    for label in frozen_labels:
        if not {"query_id", "tool_id", "relevance"} <= set(label):
            raise ValueError("Missing frozen relevance judgment fields")
        key = (label["query_id"], label["tool_id"])
        if key in legacy_grades:
            raise ValueError("Duplicate frozen relevance judgment")
        if str(label["relevance"]) not in {"0", "1", "2"}:
            raise ValueError("Frozen relevance must be 0, 1 or 2")
        legacy_grades[key] = int(label["relevance"])
    if set(legacy_grades) != {
        (query_id, tool_id) for query_id in frozen_ids for tool_id in legacy_tools
    }:
        raise ValueError("Frozen judgments must cover exactly the legacy query/catalog product")
    queries, labels = [], []
    families, texts, directly_covered = set(), set(), set()
    split_classes = defaultdict(set)
    new_id = max_id
    for scenario in scenarios:
        _fields(scenario, SCENARIO_FIELDS, "scenario")
        family = scenario["family_id"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", family) or family in families:
            raise ValueError(f"Duplicate or invalid scenario family: {family}")
        families.add(family)
        split = scenario["split"]
        if split not in {"train", "validation", "test"} or not scenario["category"].strip():
            raise ValueError(f"Invalid split or empty category: {family}")
        if (scenario["annotation_origin"], scenario["review_status"]) != (
            ANNOTATION_ORIGIN,
            REVIEW_STATUS,
        ):
            raise ValueError(f"Unexpected annotation provenance: {family}")
        if not scenario["rationale"].strip():
            raise ValueError(f"Missing functional rationale: {family}")
        grades, evidence = _grades(scenario, tool_ids)
        changes = (reviewed_changes or {}).get(family, {})
        split_classes[split].add(bool(grades))
        if family not in frozen_by_family:
            directly_covered.update(tool_id for tool_id, grade in grades.items() if grade == 2)
        for version in range(1, 4):
            text = scenario[f"query_{version}"]
            normalized = _normalized_query(text)
            if not normalized or normalized in texts:
                raise ValueError(f"Empty or duplicate normalized query: {family}")
            texts.add(normalized)
            if family in frozen_by_family:
                query = dict(frozen_by_family[family][version - 1])
                if (text, split, scenario["category"]) != (
                    query["query_text"],
                    query["split"],
                    query["category"],
                ):
                    raise ValueError(
                        f"A frozen query text/split/category was changed: {query['query_id']}"
                    )
                query_id = query["query_id"]
                for tool_id in legacy_tools:
                    old_grade = legacy_grades[(query_id, tool_id)]
                    new_grade = grades.get(tool_id, 0)
                    if new_grade != old_grade and changes.get(tool_id) != [old_grade, new_grade]:
                        raise ValueError(
                            f"A frozen legacy relevance grade was changed: {query_id}/{tool_id}"
                        )
            else:
                new_id += 1
                query_id = f"q{new_id:03d}"
                query = {
                    "query_id": query_id,
                    "family_id": family,
                    "category": scenario["category"],
                    "split": split,
                    "query_text": text,
                    "origin": ANNOTATION_ORIGIN,
                }
            queries.append(query)
            for tool in catalog:
                tool_id = tool["tool_id"]
                relevance = grades.get(tool_id, 0)
                labels.append(
                    {
                        "query_id": query_id,
                        "tool_id": tool_id,
                        "relevance": relevance,
                        "annotation_method": "source_capability_mapping"
                        if relevance
                        else "scope_exclusion",
                        "annotation_origin": ANNOTATION_ORIGIN,
                        "review_status": REVIEW_STATUS,
                        "independently_reviewed": "false",
                        "evidence_url": evidence.get(tool_id, ""),
                    }
                )
    if not extension_tools <= directly_covered:
        raise ValueError(
            f"New tools without a direct new-family scenario: {sorted(extension_tools - directly_covered)}"
        )
    for split in ["validation", "test"]:
        if split_classes[split] != {True, False}:
            raise ValueError(f"{split} must contain answerable and no-answer scenario families")
    return queries, labels


def expected_outputs(root: Path = ROOT) -> dict[Path, bytes]:
    tools = read_csv(root / "data/raw/tools.csv", TOOL_FIELDS)
    extension = read_csv(root / "data/raw/hw3_catalog_extension.csv", TOOL_FIELDS)
    scenarios = read_csv(root / "data/raw/hw3_100_scenarios.csv", SCENARIO_FIELDS)
    reviewed = read_label_review(root, scenarios, {row["tool_id"] for row in tools + extension})
    queries, labels = build_dataset(
        tools,
        extension,
        scenarios,
        read_csv(root / "data/processed/queries.csv", QUERY_FIELDS),
        read_csv(root / "data/processed/relevance_labels.csv"),
        reviewed_changes=reviewed,
    )
    return {
        root / CATALOG_PATH: render_csv(TOOL_FIELDS, tools + extension),
        root / QUERIES_PATH: render_csv(QUERY_FIELDS, queries),
        root / LABELS_PATH: render_csv(LABEL_FIELDS, labels),
    }


def check_outputs(outputs: dict[Path, bytes]) -> None:
    for path, expected in outputs.items():
        if not path.is_file() or path.read_bytes() != expected:
            raise ValueError(
                f"Stale or missing expanded benchmark: {path}; run scripts/build_hw3_100.py"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="compare generated CSVs without writing"
    )
    args = parser.parse_args()
    try:
        outputs = expected_outputs()
        if args.check:
            check_outputs(outputs)
        else:
            for path, payload in outputs.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    queries = list(csv.DictReader(io.StringIO(outputs[ROOT / QUERIES_PATH].decode("utf-8"))))
    splits = Counter(query["split"] for query in queries)
    print(
        f"{'Verified' if args.check else 'Generated'} 100 tools, {len(queries)} queries; split={dict(splits)}"
    )


if __name__ == "__main__":
    main()
