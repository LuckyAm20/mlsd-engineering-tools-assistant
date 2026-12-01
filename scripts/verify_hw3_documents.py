"""Verify the frozen HW3 document supplement without network requests."""

import argparse
import csv
import hashlib
import re
from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
CATALOG = "data/raw/hw3_catalog_extension.csv"
MANIFEST = "data/raw/hw3_documents_manifest.csv"
SNAPSHOTS = "data/raw/hw3_documents"
FIELDS = (
    "tool_id",
    "artifact_type",
    "repository_url",
    "source_path",
    "source_url",
    "commit_sha",
    "git_blob_sha1",
    "download_url",
    "local_path",
    "sha256",
    "size_bytes",
    "retrieved_at_utc",
    "transport",
    "license_evidence",
)


def _git_blob_sha1(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data, usedforsecurity=False).hexdigest()


def _https(url: str) -> bool:
    parsed = urlsplit(url)
    return parsed.scheme == "https" and bool(parsed.hostname) and parsed.username is None


def _relative(value: str) -> bool:
    path = PurePosixPath(value)
    return bool(path.parts) and not path.is_absolute() and ".." not in path.parts


def _check_row(row: dict[str, str], root: Path) -> Path:
    tool = row["tool_id"]
    kind = row["artifact_type"]
    transport = row["transport"]
    if (
        not re.fullmatch(r"[a-z0-9_]+", tool)
        or kind not in {"document", "license", "notice"}
        or transport not in {"raw", "git", "gitiles", "notes"}
    ):
        raise ValueError(f"Unknown artifact or transport for {tool}")
    snapshot_root = (root / SNAPSHOTS).resolve()
    path_root = (snapshot_root / tool).resolve()
    path = (root / row["local_path"]).resolve()
    if (
        not snapshot_root.is_relative_to(root.resolve())
        or not path_root.is_relative_to(snapshot_root)
        or not path.is_relative_to(path_root)
        or not _relative(row["source_path"])
        or not _relative(row["local_path"])
    ):
        raise ValueError(f"Snapshot path outside the source directory for {tool}")
    if not _https(row["source_url"]) or not row["license_evidence"]:
        raise ValueError(f"Missing HTTPS source or license evidence for {tool}")
    if transport == "notes":
        if kind != "document" or row["git_blob_sha1"] or row["download_url"]:
            raise ValueError(f"Local notes incorrectly described as upstream bytes for {tool}")
    else:
        if (
            not _https(row["repository_url"])
            or not re.fullmatch(r"[0-9a-f]{40}", row["commit_sha"])
            or not re.fullmatch(r"[0-9a-f]{40}", row["git_blob_sha1"])
        ):
            raise ValueError(f"Unpinned upstream snapshot for {tool}")
        if transport in {"raw", "gitiles"} and not _https(row["download_url"]):
            raise ValueError(f"Missing raw document URL for {tool}")
    date = datetime.fromisoformat(row["retrieved_at_utc"].replace("Z", "+00:00"))
    if date.utcoffset() is None:
        raise ValueError(f"Missing retrieval time zone for {tool}")
    data = path.read_bytes()
    data.decode("utf-8")
    if (
        not data.strip()
        or int(row["size_bytes"]) != len(data)
        or row["sha256"] != hashlib.sha256(data).hexdigest()
        or (transport != "notes" and row["git_blob_sha1"] != _git_blob_sha1(data))
    ):
        raise ValueError(f"Snapshot checksum or size mismatch for {row['local_path']}")
    return path


def verify_snapshot(root: Path = ROOT) -> list[dict[str, str]]:
    """Return records after checking file hashes, coverage and license sidecars."""
    with (root / CATALOG).open(encoding="utf-8", newline="") as stream:
        tools = [row["tool_id"] for row in csv.DictReader(stream)]
    if len(tools) != 82 or len(tools) != len(set(tools)):
        raise ValueError("The HW3 supplement must contain 82 unique tools")
    with (root / MANIFEST).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Unexpected HW3 snapshot manifest columns")
        rows = list(reader)
    paths = set()
    documents: Counter[str] = Counter()
    upstream = set()
    licenses = set()
    expected_tools = set(tools)
    for row in rows:
        if None in row or None in row.values() or row["tool_id"] not in expected_tools:
            raise ValueError("Malformed HW3 snapshot record or unknown tool")
        path = _check_row(row, root)
        if path in paths:
            raise ValueError(f"Duplicate snapshot path: {row['local_path']}")
        paths.add(path)
        if row["artifact_type"] == "document":
            documents[row["tool_id"]] += 1
            if row["transport"] != "notes":
                upstream.add(row["tool_id"])
        elif row["artifact_type"] == "license":
            licenses.add(row["tool_id"])
    if documents != Counter(tools):
        raise ValueError("Each HW3 tool must have exactly one searchable document")
    if upstream != licenses:
        raise ValueError("Every upstream document must include its license sidecar")
    stored = {path.resolve() for path in (root / SNAPSHOTS).rglob("*") if path.is_file()}
    if paths != stored:
        raise ValueError("HW3 snapshot tree contains files missing from the manifest")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    rows = verify_snapshot()
    docs = [row for row in rows if row["artifact_type"] == "document"]
    notes = sum(row["transport"] == "notes" for row in docs)
    print(
        f"Verified {len(docs) - notes} upstream texts, {notes} local notes, "
        f"and {len(rows) - len(docs)} license/notice files"
    )


if __name__ == "__main__":
    main()
