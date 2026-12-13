"""Measure closed-loop HTTP load against a local HW4 gateway."""

import argparse
import csv
import http.client
import json
import math
import platform
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

CASES = (
    ("bandwidth", "Чем измерить TCP и UDP пропускную способность сети?", "ok"),
    ("smart", "Как проверить износ и температуру накопителя по SMART?", "ok"),
    ("syscalls", "Как записать системные вызовы запущенного процесса в Linux?", "ok"),
    ("ocr", "Чем распознать текст на отсканированном архивном документе?", "no_answer"),
    ("pdf", "Как изменить текст внутри PDF без конвертации?", "no_answer"),
)
BODY_LIMIT = 512 * 1024


@dataclass(frozen=True)
class Sample:
    case_id: str
    expected: str
    http_status: int
    outcome: str
    duration_ms: float
    reply: str = ""


def json_reply(response: http.client.HTTPResponse) -> dict:
    if not response.getheader("Content-Type", "").startswith("application/json"):
        raise ValueError("Expected a JSON response")
    body = response.read(BODY_LIMIT + 1)
    if len(body) > BODY_LIMIT:
        raise ValueError("Oversized response")
    value = json.loads(body)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def validate_reply(value: dict, query: str, version: str, catalog: dict) -> str:
    status = value.get("status")
    if value.get("query_text") != query or value.get("catalog_version") != version:
        raise ValueError("Search reply changed query or catalog identity")
    if value.get("generation_used") is not False:
        raise ValueError("Expected the BM25 service")
    recommendations, sources = value.get("recommendations"), value.get("sources")
    if not isinstance(recommendations, list) or not isinstance(sources, list):
        raise ValueError("Expected recommendation and source lists")
    if (
        status == "no_answer"
        and value.get("generation_state") == "no_context"
        and not recommendations
        and not sources
    ):
        return "no_answer"
    if (
        status != "ok"
        or value.get("generation_state") != "not_requested"
        or not 1 <= len(recommendations) <= 3
    ):
        raise ValueError("Invalid answer status or cardinality")
    by_id = {source["source_id"]: source for source in sources}
    if len(by_id) != len(sources) or len({rec["tool_id"] for rec in recommendations}) != len(
        recommendations
    ):
        raise ValueError("Repeated source or recommendation")
    referenced = set()
    for rec in recommendations:
        ids = rec["source_ids"]
        if (
            not isinstance(ids, list)
            or not ids
            or len(set(ids)) != len(ids)
            or not isinstance(rec["reason"], str)
            or not rec["reason"].strip()
            or catalog[rec["tool_id"]] != (rec["name"], rec["source_url"], rec["description_ru"])
        ):
            raise ValueError("Invalid recommendation or catalog identity")
        for source_id in ids:
            source = by_id[source_id]
            start, end = source["line_start"], source["line_end"]
            if (
                not isinstance(source_id, str)
                or not source_id
                or any(source[key] != rec[key] for key in ("tool_id", "name", "source_url"))
                or not isinstance(source["text"], str)
                or not source["text"].strip()
                or type(start) is not int
                or type(end) is not int
                or not 1 <= start <= end
            ):
                raise ValueError("Invalid citation or line range")
            referenced.add(source_id)
    if referenced != set(by_id):
        raise ValueError("Unreferenced source")
    return "ok"


def sample(
    connection: http.client.HTTPConnection, index: int, version: str, catalog: dict
) -> Sample:
    case_id, query, expected = CASES[index % len(CASES)]
    started = time.perf_counter()
    code = 0
    reply = ""
    try:
        body = json.dumps({"query": query}, ensure_ascii=False).encode("utf-8")
        connection.request("POST", "/api/v1/search", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        code = response.status
        value = json_reply(response)
        if code == 200:
            reply = validate_reply(value, query, version, catalog)
            outcome = "ok"
        elif (
            code == 503
            and isinstance(value.get("detail"), dict)
            and value["detail"].get("code") == "overloaded"
            and response.getheader("Retry-After")
        ):
            outcome = "overloaded"
        else:
            outcome = "http_error"
    except (OSError, http.client.HTTPException):
        outcome = "transport_error"
        connection.close()
    except (ValueError, KeyError, TypeError, AttributeError):
        outcome = "invalid_reply"
        connection.close()
    return Sample(case_id, expected, code, outcome, (time.perf_counter() - started) * 1000, reply)


def issue_requests(
    port: int,
    concurrency: int,
    count: int,
    timeout: float,
    deadline: float,
    version: str,
    catalog: dict,
) -> tuple[float, list[Sample]]:
    workers = min(concurrency, count)
    barrier = threading.Barrier(workers)
    started = time.perf_counter()
    end = started + deadline

    def worker(worker_id: int) -> list[Sample]:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        batch = []
        try:
            barrier.wait(timeout=timeout)
            for index in range(worker_id, count, workers):
                if time.perf_counter() >= end:
                    break
                batch.append(sample(connection, index, version, catalog))
        finally:
            connection.close()
        return batch

    with ThreadPoolExecutor(max_workers=workers) as executor:
        records = [row for batch in executor.map(worker, range(workers)) for row in batch]
    return time.perf_counter() - started, records


def latency_summary(durations: list[float]) -> dict[str, float | None]:
    values = sorted(durations)
    return {
        f"p{int(p * 100)}": round(values[math.ceil(p * len(values)) - 1], 3) if values else None
        for p in (0.50, 0.95, 0.99)
    }


def summarize(concurrency: int, requested: int, elapsed: float, records: list[Sample]) -> dict:
    counts = Counter(row.outcome for row in records)
    valid = [row for row in records if row.outcome == "ok"]
    return {
        "concurrency": concurrency,
        "requested": requested,
        "completed": len(records),
        "unfinished": requested - len(records),
        "elapsed_seconds": round(elapsed, 6),
        "outcomes": {
            key: counts[key]
            for key in ("ok", "overloaded", "http_error", "transport_error", "invalid_reply")
        },
        "http_statuses": dict(sorted(Counter(row.http_status for row in records).items())),
        "expected_status_mismatches": sum(row.reply != row.expected for row in valid),
        "responses_per_second": round((len(records) - counts["transport_error"]) / elapsed, 3),
        "successful_per_second": round(len(valid) / elapsed, 3),
        "all_latency_ms": latency_summary([row.duration_ms for row in records]),
        "successful_latency_ms": latency_summary([row.duration_ms for row in valid]),
    }


def read_catalog_snapshot(port: int, timeout: float) -> tuple[dict, dict]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("GET", "/readyz")
        response = connection.getresponse()
        reply = json_reply(response)
        if (
            response.status != 200
            or reply.get("status") != "ready"
            or reply.get("catalog_size") not in {18, 100}
            or not isinstance(reply.get("catalog_version"), str)
        ):
            raise ValueError("The gateway is not serving a ready catalog")
        connection.request("GET", "/api/v1/catalog")
        response = connection.getresponse()
        catalog = json_reply(response)
        if (
            response.status != 200
            or catalog.get("catalog_size") != reply["catalog_size"]
            or catalog.get("catalog_version") != reply["catalog_version"]
            or not isinstance(catalog.get("tools"), list)
        ):
            raise ValueError("The catalog differs from the readiness snapshot")
        cards = {
            card["tool_id"]: (card["name"], card["source_url"], card["description_ru"])
            for card in catalog["tools"]
        }
        if len(cards) != len(catalog["tools"]) or len(cards) != reply["catalog_size"]:
            raise ValueError("Invalid catalog size or duplicate tools")
        if any(
            not url.startswith("https://") or not purpose.strip()
            for _, url, purpose in cards.values()
        ):
            raise ValueError("A catalog card needs an HTTPS source and a description")
        return reply, cards
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 8, 24])
    parser.add_argument("--requests", type=int, default=600, help="Measured requests per tier")
    parser.add_argument("--warmup", type=int, default=50, help="Excluded warm-up requests per tier")
    parser.add_argument("--timeout", type=float, default=5, help="Client timeout in seconds")
    parser.add_argument(
        "--deadline",
        type=float,
        default=120,
        help="Stop issuing requests after this many seconds per tier",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--raw-csv", type=Path)
    args = parser.parse_args()
    try:
        url = urlsplit(args.base_url)
        port = url.port
    except ValueError:
        parser.error("--base-url must be a loopback HTTP URL with an explicit port")
    if (
        port is None
        or url.scheme != "http"
        or url.netloc
        not in {
            f"127.0.0.1:{port}",
            f"localhost:{port}",
        }
    ):
        parser.error("--base-url must be a loopback HTTP URL with an explicit port")
    if url.path not in {"", "/"} or url.query or url.fragment:
        parser.error("--base-url must be an origin")
    if not 1 <= args.requests <= 100_000 or not 0 <= args.warmup <= 100_000:
        parser.error("Request count or warm-up is outside the supported range")
    if any(not 1 <= value <= 64 for value in args.concurrency):
        parser.error("Concurrency must be between 1 and 64")
    if not all(math.isfinite(x) and x > 0 for x in (args.timeout, args.deadline)):
        parser.error("Timeout and deadline must be positive finite values")
    try:
        readiness, catalog = read_catalog_snapshot(port, args.timeout)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        http.client.HTTPException,
    ) as error:
        parser.exit(1, f"Could not read the service catalog: {error}\n")
    version = readiness["catalog_version"]
    results = []
    raw = []
    for concurrency in args.concurrency:
        if args.warmup:
            issue_requests(
                port, concurrency, args.warmup, args.timeout, args.deadline, version, catalog
            )
        elapsed, records = issue_requests(
            port, concurrency, args.requests, args.timeout, args.deadline, version, catalog
        )
        results.append(summarize(concurrency, args.requests, elapsed, records))
        if args.raw_csv:
            raw.extend({"concurrency": concurrency, **asdict(row)} for row in records)
    report = {
        "target": args.base_url,
        "catalog": readiness,
        "client": {"python": platform.python_version(), "platform": platform.platform()},
        "workload": {
            "mode": "closed_loop_keep_alive",
            "requests_per_tier": args.requests,
            "warmup_per_tier": args.warmup,
            "timeout_seconds": args.timeout,
            "issue_deadline_seconds": args.deadline,
            "cases": [
                {"id": name, "query": text, "expected": expected} for name, text, expected in CASES
            ],
        },
        "tiers": results,
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    if args.raw_csv and raw:
        args.raw_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.raw_csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(raw[0]))
            writer.writeheader()
            writer.writerows(raw)


if __name__ == "__main__":
    main()
