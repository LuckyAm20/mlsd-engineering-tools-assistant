"""Build or check the catalog judgments, preserving the original query split."""

import argparse
import csv
import io
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VALIDATION_FAMILIES = {"storage_nvme", "debug_cpu", "mon_dashboard"}
TEST_FAMILIES = {"storage_health", "network_bandwidth", "out_of_scope"}
SCENARIO_FIELDS = [
    "family_id",
    "category",
    "query_1",
    "query_2",
    "query_3",
    "relevance_2",
    "relevance_1",
]
VALIDATION_FIELDS = SCENARIO_FIELDS + ["answerable", "review_status", "rationale"]
QUERY_FIELDS = ["query_id", "family_id", "category", "split", "query_text", "origin"]
JUDGMENT_FIELDS = [
    "query_id",
    "tool_id",
    "relevance",
    "annotation_method",
    "reviewed_by_domain_expert",
    "annotation_source",
    "review_status",
    "independently_reviewed",
]


def read_csv(path: Path, fields: list[str] | None = None) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if fields is not None and reader.fieldnames != fields:
            raise ValueError(f"Unexpected CSV schema: {path}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"Malformed CSV row: {path}")
    return rows


def _mapping(scenario: dict[str, str], tool_ids: set[str]) -> dict[int, set[str]]:
    relevant = {}
    for grade in [1, 2]:
        value = scenario[f"relevance_{grade}"]
        parts = value.split(";") if value else []
        if any(not part or part != part.strip() for part in parts) or len(parts) != len(set(parts)):
            raise ValueError(f"Malformed relevance mapping: {scenario['family_id']}")
        relevant[grade] = set(parts)
    if relevant[1] & relevant[2]:
        raise ValueError(f"Conflicting relevance grades: {scenario['family_id']}")
    if (relevant[1] | relevant[2]) - tool_ids:
        raise ValueError(f"Unknown tool in relevance mapping: {scenario['family_id']}")
    return relevant


def build_dataset(
    tools: list[dict[str, str]],
    scenarios: list[dict[str, str]],
    validation_scenarios: list[dict[str, str]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Expand scenario mappings; supplemental families are always validation-only."""
    tool_ids = [tool.get("tool_id", "") for tool in tools]
    if not tool_ids or not all(tool_ids) or len(tool_ids) != len(set(tool_ids)):
        raise ValueError("Tool IDs must be nonempty and unique")
    if not scenarios:
        raise ValueError("The original scenario set must not be empty")
    categories = {tool.get("category") for tool in tools} | {"other"}
    families, query_texts = set(), set()
    queries: list[dict[str, object]] = []
    judgments: list[dict[str, object]] = []
    for extension, source_rows in [(False, scenarios), (True, validation_scenarios)]:
        for scenario in source_rows:
            required = VALIDATION_FIELDS if extension else SCENARIO_FIELDS
            if set(scenario) != set(required) or any(scenario[key] is None for key in required):
                raise ValueError("Unexpected scenario fields or missing values")
            family = scenario["family_id"]
            if not re.fullmatch(r"[a-z0-9_]+", family) or family in families:
                raise ValueError(f"Invalid or repeated scenario family: {family}")
            families.add(family)
            if scenario["category"] not in categories:
                raise ValueError(f"Unknown scenario category: {family}")
            relevant = _mapping(scenario, set(tool_ids))
            status = scenario["review_status"] if extension else "author_domain_expert"
            if status not in {"author_domain_expert", "proposed_for_author_validation"}:
                raise ValueError(f"Unknown review status: {family}")
            if extension:
                if scenario["answerable"] not in {"true", "false"}:
                    raise ValueError(f"Invalid answerable flag: {family}")
                if (scenario["answerable"] == "true") != bool(relevant[1] | relevant[2]):
                    raise ValueError(f"Answerable flag disagrees with relevance: {family}")
                if not scenario["rationale"].strip():
                    raise ValueError(f"Missing validation rationale: {family}")
            split = (
                "validation"
                if extension
                else "test"
                if family in TEST_FAMILIES
                else "validation"
                if family in VALIDATION_FAMILIES
                else "train"
            )
            for version in range(1, 4):
                text = scenario[f"query_{version}"]
                normalized = " ".join(text.casefold().split())
                if not normalized or normalized in query_texts:
                    raise ValueError(f"Empty or repeated query text: {family}")
                query_texts.add(normalized)
                query_id = f"q{len(queries) + 1:03d}"
                queries.append(
                    {
                        "query_id": query_id,
                        "family_id": family,
                        "category": scenario["category"],
                        "split": split,
                        "query_text": text,
                        "origin": "validation_scenario" if extension else "author_scenario",
                    }
                )
                for tool_id in tool_ids:
                    label = 2 if tool_id in relevant[2] else 1 if tool_id in relevant[1] else 0
                    judgments.append(
                        {
                            "query_id": query_id,
                            "tool_id": tool_id,
                            "relevance": label,
                            "annotation_method": (
                                "capability_mapping_positive"
                                if label
                                else "not_in_capability_mapping"
                            ),
                            "reviewed_by_domain_expert": str(
                                status == "author_domain_expert"
                            ).lower(),
                            "annotation_source": "validation_extension" if extension else "author",
                            "review_status": status,
                            "independently_reviewed": "false",
                        }
                    )
    return queries, judgments


def render_csv(fields: list[str], rows: list[dict[str, object]]) -> bytes:
    target = io.StringIO(newline="")
    writer = csv.DictWriter(target, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return target.getvalue().encode("utf-8")


def expected_outputs(root: Path = ROOT) -> dict[Path, bytes]:
    queries, judgments = build_dataset(
        read_csv(root / "data/raw/tools.csv"),
        read_csv(root / "data/raw/query_scenarios.csv", SCENARIO_FIELDS),
        read_csv(root / "data/raw/validation_scenarios.csv", VALIDATION_FIELDS),
    )
    return {
        root / "data/processed/queries.csv": render_csv(QUERY_FIELDS, queries),
        root / "data/processed/relevance_labels.csv": render_csv(JUDGMENT_FIELDS, judgments),
    }


def check_outputs(outputs: dict[Path, bytes]) -> None:
    for path, expected in outputs.items():
        if not path.is_file() or path.read_bytes() != expected:
            raise ValueError(
                f"Stale or missing processed data: {path}; run scripts/build_dataset.py"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="verify generated files without writing"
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
    queries = list(csv.DictReader(io.StringIO(next(iter(outputs.values())).decode("utf-8"))))
    print(
        f"{'Verified' if args.check else 'Generated'} {len(queries)} queries and their tool judgments"
    )


if __name__ == "__main__":
    main()
