"""Verify the pinned upstream document snapshot, or restore it with --download."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import subprocess
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ROOT / "data/raw/documents"
MANIFEST = ROOT / "data/raw/documents_manifest.csv"
FIELDS = [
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
]


def git_blob_sha1(payload: bytes) -> str:
    header = f"blob {len(payload)}\0".encode()
    return hashlib.sha1(header + payload, usedforsecurity=False).hexdigest()


def read_manifest() -> list[dict[str, str]]:
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected document manifest schema")
        rows = list(reader)
    if not rows:
        raise ValueError("Empty document manifest")
    paths = []
    for row in rows:
        if any(value is None or not value for value in row.values()):
            raise ValueError("Missing document manifest value")
        if row["artifact_type"] not in {"document", "license", "notice"}:
            raise ValueError("Unknown artifact_type")
        if row["transport"] not in {"raw", "git"}:
            raise ValueError("Unknown document transport")
        if not re.fullmatch(r"[a-z0-9_]+", row["tool_id"]):
            raise ValueError("Invalid tool_id")
        for name, length in [("commit_sha", 40), ("git_blob_sha1", 40), ("sha256", 64)]:
            if not re.fullmatch(f"[0-9a-f]{{{length}}}", row[name]):
                raise ValueError(f"Invalid {name}")
        source = PurePosixPath(row["source_path"])
        if source.is_absolute() or ".." in source.parts:
            raise ValueError("Source paths must be relative to the upstream repository")
        prefix = f"data/raw/documents/{row['tool_id']}/"
        path = ROOT / row["local_path"]
        if not row["local_path"].startswith(prefix) or not path.resolve().is_relative_to(
            DOCUMENTS.resolve()
        ):
            raise ValueError("Document path is outside its snapshot directory")
        if int(row["size_bytes"]) <= 0:
            raise ValueError("Empty upstream file")
        timestamp = datetime.fromisoformat(row["retrieved_at_utc"].replace("Z", "+00:00"))
        if timestamp.utcoffset() is None:
            raise ValueError("Retrieval time must include a timezone")
        paths.append(row["local_path"])
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate document snapshot path")
    with (ROOT / "data/raw/tools.csv").open(encoding="utf-8", newline="") as stream:
        tool_ids = [row["tool_id"] for row in csv.DictReader(stream)]
    documents = Counter(row["tool_id"] for row in rows if row["artifact_type"] == "document")
    if documents != Counter(tool_ids):
        raise ValueError("Each catalog tool must have exactly one primary document")
    notices = {row["tool_id"] for row in rows if row["artifact_type"] in {"license", "notice"}}
    if notices != set(tool_ids):
        raise ValueError("Each document must have accompanying upstream license or notice files")
    return rows


def verify_payload(row: dict[str, str], payload: bytes) -> None:
    expected = (int(row["size_bytes"]), row["sha256"], row["git_blob_sha1"])
    actual = (len(payload), hashlib.sha256(payload).hexdigest(), git_blob_sha1(payload))
    if actual != expected:
        raise ValueError(f"Snapshot checksum mismatch: {row['local_path']}")


def download_payload(row: dict[str, str], git_cache: dict, temporary_root: Path) -> bytes:
    if row["transport"] == "raw":
        request = Request(row["download_url"], headers={"User-Agent": "mlsd-document-snapshot/1"})
        with urlopen(request, timeout=45) as response:
            return response.read()
    key = (row["repository_url"], row["commit_sha"])
    if key not in git_cache:
        checkout = temporary_root / f"repository-{len(git_cache)}"
        subprocess.run(["git", "init", "-q", str(checkout)], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(checkout),
                "fetch",
                "--quiet",
                "--depth=1",
                row["repository_url"],
                row["commit_sha"],
            ],
            check=True,
            timeout=90,
        )
        git_cache[key] = checkout
    result = subprocess.run(
        [
            "git",
            "-C",
            str(git_cache[key]),
            "show",
            f"{row['commit_sha']}:{row['source_path']}",
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    return result.stdout


def restore(rows: list[dict[str, str]]) -> None:
    """Restore missing or changed files without resolving branches or changing the manifest."""
    git_cache = {}
    with tempfile.TemporaryDirectory(prefix="mlsd-upstream-documents-") as directory:
        for row in rows:
            path = ROOT / row["local_path"]
            if path.is_file():
                try:
                    verify_payload(row, path.read_bytes())
                    continue
                except ValueError:
                    pass
            payload = download_payload(row, git_cache, Path(directory))
            verify_payload(row, payload)
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
            try:
                temporary.write_bytes(payload)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)


def verify_snapshot() -> list[dict[str, str]]:
    rows = read_manifest()
    for row in rows:
        path = ROOT / row["local_path"]
        if not path.is_file():
            raise ValueError(f"Missing snapshot file: {row['local_path']}; run with --download")
        verify_payload(row, path.read_bytes())
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify local files without network")
    mode.add_argument("--download", action="store_true", help="restore the pinned source snapshot")
    args = parser.parse_args()
    if args.download:
        restore(read_manifest())
    rows = verify_snapshot()
    count = sum(row["artifact_type"] == "document" for row in rows)
    print(f"Verified {count} upstream documents and {len(rows) - count} license/notice files")


if __name__ == "__main__":
    main()
