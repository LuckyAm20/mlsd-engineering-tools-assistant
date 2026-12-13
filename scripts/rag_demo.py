"""Recommend catalog tools with excerpts from the frozen source documents."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd

from scripts.hw3_rankers import BM25Index, CatalogFeatures, tokenize
from scripts.rag_generation import OllamaGenerator, validate_generation
from scripts.run_hw3_100 import (
    CARD_BASELINE,
    DOC_SUPPORT_WEIGHT,
    MANIFESTS,
    SUPPORT,
    DocumentIndex,
    input_sha256,
    read_source_documents,
)

ROOT = Path(__file__).resolve().parents[1]
TOP_K = 3
EXPANDED_CONTEXT_K = 10
MAX_QUERY_CHARS = 1000
MAX_EXCERPT_CHARS = 650
CATALOG_INPUTS = {
    18: ("data/raw/tools.csv", "reports/hw3/config.json", MANIFESTS[:1]),
    100: ("data/processed/hw3_100_tools.csv", "reports/hw3_100/config.json", MANIFESTS),
}


class Generator(Protocol):
    def generate(self, context: dict) -> dict: ...


@dataclass(frozen=True)
class Excerpt:
    text: str
    line_start: int
    line_end: int


def excerpt_candidates(document: str, *, max_lines: int = 4) -> Iterator[tuple[Excerpt, list[str]]]:
    lines = document.splitlines()
    buffer = []
    start = 1
    for number, line in enumerate(lines + [""], start=1):
        if line.strip():
            if not buffer:
                start = number
            buffer.append(line)
            continue
        # Split long passages at source line boundaries. A long individual line is capped.
        for offset in range(0, len(buffer), max_lines):
            passage = buffer[offset : offset + max_lines]
            if len(passage) > 1 and re.fullmatch(r"[=~\-]{3,}", passage[-1].strip()):
                passage.pop()
            text = "\n".join(passage)
            if len(text) > MAX_EXCERPT_CHARS:
                prefix = text[:MAX_EXCERPT_CHARS]
                split = max(prefix.rfind(" "), prefix.rfind("\n"))
                text = prefix[:split] if split > MAX_EXCERPT_CHARS // 2 else prefix
            text = text.rstrip()
            clean = re.sub(r"!\[[^]]*\]\([^)]*\)|https?://[^\s)>]+", " ", text)
            terms = tokenize(clean)
            if terms:
                line_start = start + offset
                yield Excerpt(text, line_start, line_start + text.count("\n")), terms
        buffer = []


class PassageIndex:
    def __init__(
        self, content: str, *, max_lines: int = 4, ignored_terms: frozenset[str] = frozenset()
    ):
        candidates = list(excerpt_candidates(content, max_lines=max_lines))
        if not candidates:
            raise ValueError("Source document has no indexable excerpt")
        self.excerpts, tokens = zip(*candidates, strict=True)
        self.index = BM25Index(list(tokens))
        self.ignored_terms = ignored_terms

    def select(self, query_terms: list[str], card_terms: list[str]) -> Excerpt:
        # English card vocabulary helps select an excerpt for a Russian query.
        if self.ignored_terms:
            query_terms = [term for term in query_terms if term not in self.ignored_terms]
            card_terms = [term for term in card_terms if term not in self.ignored_terms]
        query_scores = self.index.score(query_terms)
        card_scores = self.index.score(card_terms)
        best = int((query_scores + 0.25 * card_scores).argmax())
        return self.excerpts[best]


class RagDemo:
    def __init__(self, root: Path = ROOT, catalog_size: int = 100):
        if catalog_size not in CATALOG_INPUTS:
            raise ValueError("Demo catalog size must be 18 or 100")
        tools_path, config_path, manifests = CATALOG_INPUTS[catalog_size]
        config = json.loads((root / config_path).read_text(encoding="utf-8"))
        version = hashlib.sha256()
        for path in (tools_path, *manifests, config_path):
            digest = input_sha256(root / path)
            expected = config["input_sha256"].get(path)
            if expected is not None and digest != expected:
                raise ValueError(f"Demo input differs from the offline benchmark: {path}")
            version.update(digest.encode("ascii"))

        self.catalog_size = catalog_size
        self.catalog_version = f"hw3-{catalog_size}:{version.hexdigest()}"
        tools = pd.read_csv(root / tools_path, keep_default_na=False)
        if len(tools) != catalog_size:
            raise ValueError(f"Expected {catalog_size} catalog tools")
        self.features = CatalogFeatures(tools)
        self.tools = self.features.tools.set_index("tool_id")
        tool_ids = self.tools.index.tolist()
        self.sources = read_source_documents(root, tool_ids, manifests)
        if any(not source.source_url.startswith("https://") for source in self.sources.values()):
            raise ValueError("The demo requires an HTTPS source URL for every catalog tool")
        self.passages: dict[str, PassageIndex] = {}
        self.documents = None
        if catalog_size == 100:
            if config["support"] != {"column": SUPPORT, "document_weight": DOC_SUPPORT_WEIGHT}:
                raise ValueError("Unknown 100-tool support formula")
            self.documents = DocumentIndex(
                tool_ids, {tool_id: doc.content for tool_id, doc in self.sources.items()}
            )
        elif config["baseline"] != CARD_BASELINE:
            raise ValueError("Unknown 18-tool baseline")
        self.threshold = float(config["threshold" if self.documents is not None else "tau"])
        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("Invalid refusal threshold")

    def context(
        self, query_text: str, all_catalog: bool = False, *, expand_to_ten: bool = False
    ) -> dict:
        query_text = query_text.strip()
        if not query_text or len(query_text) > MAX_QUERY_CHARS:
            raise ValueError(f"Enter a query of 1 to {MAX_QUERY_CHARS} characters")
        if all_catalog and self.catalog_size != 18:
            raise ValueError("Full-catalog context is limited to the 18-tool comparison")
        if expand_to_ten and self.catalog_size != 100:
            raise ValueError("Expanded Top-10 context is limited to the 100-tool comparison")

        tokens = tokenize(query_text)
        card = self.features.bm25_ru.score(tokens)
        support = card
        if self.documents is not None:
            support = card + DOC_SUPPORT_WEIGHT * self.documents.score_query(query_text)
        ranked = sorted(
            zip(self.tools.index, card, support, strict=True),
            key=lambda row: (-row[1], row[0]),
        )
        supported = [(tool_id, strength) for tool_id, _, strength in ranked if strength > 0]
        eligible = [tool_id for tool_id, strength in supported if strength >= self.threshold][
            :TOP_K
        ]
        candidates = eligible
        if all_catalog and eligible:
            candidates = eligible + [
                tool_id for tool_id in self.tools.index if tool_id not in eligible
            ]
        if expand_to_ten and eligible:
            # Expand the model's evidence after the shared refusal gate. Keep the
            # original shortlist as the ordered prefix and as the fallback.
            additional = [tool_id for tool_id, _ in supported if tool_id not in eligible]
            candidates = (eligible + additional)[:EXPANDED_CONTEXT_K]
        return {
            "query_text": query_text,
            "catalog_version": self.catalog_version,
            "retrieved_tool_ids": eligible,
            "sources": [self._source(tool_id, tokens) for tool_id in candidates],
        }

    def _source(self, tool_id: str, tokens: list[str]) -> dict:
        tool = self.tools.loc[tool_id]
        document = self.sources[tool_id]
        if tool_id not in self.passages:
            self.passages[tool_id] = PassageIndex(document.content)
        excerpt = self.passages[tool_id].select(tokens, tokenize(tool.description_en))
        return {
            "source_id": f"doc:{tool_id}:{excerpt.line_start}-{excerpt.line_end}",
            "tool_id": tool_id,
            "name": tool["name"],
            "source_url": document.source_url,
            **asdict(excerpt),
        }

    def answer(
        self,
        query_text: str,
        generator: Generator | None = None,
        all_catalog: bool = False,
        *,
        expand_to_ten: bool = False,
    ) -> dict:
        context = self.context(query_text, all_catalog=all_catalog, expand_to_ten=expand_to_ten)
        sources = {source["source_id"]: source for source in context["sources"]}
        retrieved = set(context["retrieved_tool_ids"])
        recommendations = [
            {"tool_id": source["tool_id"], "reason": source["text"], "source_ids": [source_id]}
            for source_id, source in sources.items()
            if source["tool_id"] in retrieved
        ]
        state = "not_requested" if sources else "no_context"
        if generator is not None and sources:
            try:
                result = validate_generation(generator.generate(context), context)
                recommendations = result["recommendations"]
                state = "generated"
            except (OSError, ValueError):
                state = "fallback"
        return {
            "query_text": context["query_text"],
            "catalog_version": context["catalog_version"],
            "status": "ok" if recommendations else "no_answer",
            "generation_used": state == "generated",
            "generation_state": state,
            "recommendations": [
                {
                    **recommendation,
                    "name": sources[recommendation["source_ids"][0]]["name"],
                    "source_url": sources[recommendation["source_ids"][0]]["source_url"],
                }
                for recommendation in recommendations
            ],
            "sources": context["sources"],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Question about an engineering utility")
    parser.add_argument("--catalog", type=int, choices=CATALOG_INPUTS, default=100)
    parser.add_argument("--model", help="Name of an already installed local Ollama model")
    parser.add_argument("--timeout", type=float, default=45, help="Local model timeout in seconds")
    args = parser.parse_args()
    try:
        generator = OllamaGenerator(args.model, timeout=args.timeout) if args.model else None
        response = RagDemo(catalog_size=args.catalog).answer(args.query, generator)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(response, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
