"""Reproducible EDA for the small engineering-tools retrieval dataset."""

import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = ROOT / "reports" / "figures"
STOP_WORDS = set(
    "а без бы в во для до за и из или к как какая какие какой на не но о об от по при с со "
    "у чем что чтобы это я the a an and or to of in for with is".split()
)


def content_tokens(text: str) -> list[str]:
    words = re.findall(r"[a-zа-я0-9]+", text.casefold().replace("ё", "е"))
    return [word for word in words if word not in STOP_WORDS]


def tfidf_vector(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    weights = {
        term: (1 + math.log(count)) * idf[term]
        for term, count in Counter(tokens).items()
        if term in idf
    }
    norm = math.sqrt(sum(value * value for value in weights.values()))
    return {term: value / norm for term, value in weights.items()} if norm else {}


def text_diagnostics(tools: pd.DataFrame, queries: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """Describe lexical support without fitting a supervised model or selecting thresholds."""
    descriptions = {
        "ru": tools.description_ru.tolist(),
        "bilingual": (tools.description_ru + " " + tools.description_en).tolist(),
    }
    tokens, vectors, vocabularies, matrices = {}, {}, {}, {}
    card_stats = tools[["tool_id", "name"]].copy()
    for view, texts in descriptions.items():
        tokens[view] = [content_tokens(text) for text in texts]
        frequencies = Counter(term for row in tokens[view] for term in sorted(set(row)))
        idf = {
            term: math.log((1 + len(tools)) / (1 + count)) + 1
            for term, count in frequencies.items()
        }
        vectors[view] = [tfidf_vector(row, idf) for row in tokens[view]]
        vocabularies[view] = idf
        matrix = pd.DataFrame(
            [
                [
                    sum(value * other.get(term, 0) for term, value in row.items())
                    for other in vectors[view]
                ]
                for row in vectors[view]
            ],
            index=tools.tool_id,
            columns=tools.tool_id,
        )
        matrices[view] = matrix
        card_stats[f"distinct_terms_{view}"] = [
            sum(frequencies[term] == 1 for term in set(row)) for row in tokens[view]
        ]
        neighbors = matrix.copy()
        for tool_id in tools.tool_id:
            neighbors.loc[tool_id, tool_id] = -1
        card_stats[f"nearest_{view}"] = neighbors.idxmax(axis=1).to_numpy()
        card_stats[f"nearest_cosine_{view}"] = neighbors.max(axis=1).to_numpy()
    card_pairs = pd.DataFrame(
        [
            {
                "left": tools.tool_id.iloc[i],
                "right": tools.tool_id.iloc[j],
                "cosine_ru": matrices["ru"].iloc[i, j],
                "cosine_bilingual": matrices["bilingual"].iloc[i, j],
            }
            for i in range(len(tools))
            for j in range(i + 1, len(tools))
        ]
    ).sort_values("cosine_ru", ascending=False)
    label_map = labels.set_index(["query_id", "tool_id"]).relevance.to_dict()
    query_rows, pair_rows = [], []
    for query in queries.to_dict("records"):
        terms = set(content_tokens(query["query_text"]))
        row = {
            key: query[key]
            for key in ["query_id", "family_id", "split", "query_text", "review_status"]
        }
        row["content_terms"] = len(terms)
        supports = {}
        for view in descriptions:
            row[f"coverage_{view}"] = len(terms & vocabularies[view].keys()) / max(len(terms), 1)
            query_vector = tfidf_vector(sorted(terms), vocabularies[view])
            supports[view] = [
                sum(value * card.get(term, 0) for term, value in query_vector.items())
                for card in vectors[view]
            ]
        positive_coverage = []
        for i, tool_id in enumerate(tools.tool_id):
            if query["split"] == "test" or query["review_status"] != "author_domain_expert":
                continue
            relevance = label_map[(query["query_id"], tool_id)]
            coverage = len(terms & set(tokens["bilingual"][i])) / max(len(terms), 1)
            pair_rows.append(
                {
                    "query_id": query["query_id"],
                    "tool_id": tool_id,
                    "relevance": relevance,
                    "coverage": coverage,
                    "cosine_ru": supports["ru"][i],
                    "cosine_bilingual": supports["bilingual"][i],
                }
            )
            if relevance > 0:
                positive_coverage.append(coverage)
        row["best_relevant_coverage"] = (
            max(positive_coverage) if positive_coverage else float("nan")
        )
        query_rows.append(row)
    pair_scores = pd.DataFrame(pair_rows)
    pair_summary = pair_scores.groupby("relevance").agg(
        pairs=("coverage", "size"),
        median_coverage=("coverage", "median"),
        nonzero_coverage=("coverage", lambda values: values.gt(0).mean()),
        median_cosine_ru=("cosine_ru", "median"),
        median_cosine_bilingual=("cosine_bilingual", "median"),
    )
    return {
        "cards": card_stats,
        "card_pairs": card_pairs,
        "matrix": matrices["ru"],
        "queries": pd.DataFrame(query_rows),
        "pair_scores": pair_scores,
        "pair_summary": pair_summary,
    }


def save_svg(figure, filename: str) -> None:
    path = FIGURES / filename
    figure.savefig(path, metadata={"Date": None})
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )
    plt.close(figure)


def document_diagnostics(tools: pd.DataFrame, queries: pd.DataFrame) -> dict:
    manifest = pd.read_csv(DATA / "raw/documents_manifest.csv", keep_default_na=False)
    documents = manifest[manifest.artifact_type.eq("document")]
    if not documents.tool_id.is_unique or set(documents.tool_id) != set(tools.tool_id):
        raise ValueError("Expected one source document for every tool")
    profiles, vocabulary = [], set()
    catalog = tools.set_index("tool_id")
    for document in documents.itertuples():
        path = (ROOT / document.local_path).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError("Document path is outside the repository")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != document.sha256:
            raise ValueError(f"Document checksum mismatch: {document.tool_id}")
        content = raw.decode("utf-8")
        vocabulary.update(content_tokens(content))
        tool = catalog.loc[document.tool_id]
        profiles.append(
            {
                "tool_id": document.tool_id,
                "name": tool["name"],
                "summary_words": len((tool.description_ru + " " + tool.description_en).split()),
                "document_words": len(content.split()),
                "document_bytes": len(raw),
                "unique_content_terms": len(set(content_tokens(content))),
            }
        )
    coverage = []
    for query in queries.itertuples():
        terms = set(content_tokens(query.query_text))
        coverage.append(
            {
                "query_id": query.query_id,
                "coverage_document": len(terms & vocabulary) / max(len(terms), 1),
            }
        )
    return {"profiles": pd.DataFrame(profiles), "coverage": pd.DataFrame(coverage)}


def get_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tools = pd.read_csv(DATA / "raw/tools.csv", keep_default_na=False)
    queries = pd.read_csv(DATA / "processed/queries.csv", keep_default_na=False)
    judgments = pd.read_csv(DATA / "processed/relevance_labels.csv", keep_default_na=False)
    return tools, queries, judgments


def validate(tools: pd.DataFrame, queries: pd.DataFrame, judgments: pd.DataFrame) -> dict[str, int]:
    """Validate structure and pair coverage without overstating label quality."""
    assert len(tools) > 0 and len(queries) > 0
    assert tools.tool_id.is_unique and queries.query_id.is_unique
    assert not judgments.duplicated(["query_id", "tool_id"]).any()
    assert set(judgments.relevance.unique()) <= {0, 1, 2}
    assert set(judgments.tool_id) == set(tools.tool_id)
    assert set(judgments.query_id) == set(queries.query_id)
    assert len(judgments) == len(tools) * len(queries)
    assert queries.groupby("family_id").split.nunique().max() == 1
    assert queries.groupby("family_id").size().eq(3).all()
    assert not queries.query_text.duplicated().any()
    assert set(queries.split) == {"train", "validation", "test"}
    for column in ["annotation_source", "review_status", "reviewed_by_domain_expert"]:
        assert judgments.groupby("query_id")[column].nunique().eq(1).all(), column
    assert set(judgments.review_status) <= {
        "author_domain_expert",
        "proposed_for_author_validation",
    }
    reviewed = judgments.reviewed_by_domain_expert.astype(str).str.lower().eq("true")
    assert reviewed.eq(judgments.review_status.eq("author_domain_expert")).all()
    for col in ["name", "category", "description_ru", "description_en", "source_url"]:
        assert tools[col].astype(str).str.strip().ne("").all(), col
    assert queries.query_text.astype(str).str.strip().ne("").all()
    assert tools.source_url.map(
        lambda url: urlparse(url).scheme == "https" and bool(urlparse(url).netloc)
    ).all()
    missing = int(
        tools.isna().sum().sum() + queries.isna().sum().sum() + judgments.isna().sum().sum()
    )
    return {
        "missing_cells": missing,
        "duplicate_tool_ids": int(tools.tool_id.duplicated().sum()),
        "duplicate_query_texts": int(queries.query_text.duplicated().sum()),
        "duplicate_pairs": int(judgments.duplicated(["query_id", "tool_id"]).sum()),
    }


def query_audit(queries: pd.DataFrame, judgments: pd.DataFrame) -> pd.DataFrame:
    """Keep answer availability and human-review provenance separate."""
    audit = judgments.groupby("query_id", as_index=False).agg(
        relevant_tools=("relevance", lambda values: int(values.gt(0).sum())),
        review_status=("review_status", "first"),
        annotation_source=("annotation_source", "first"),
    )
    audit = queries.merge(audit, on="query_id", validate="one_to_one")
    audit["answerable"] = audit.relevant_tools.gt(0)
    audit["expert_reviewed"] = audit.review_status.eq("author_domain_expert")
    return audit


def make_charts() -> dict[str, object]:
    tools, queries, judgments = get_data()
    quality = validate(tools, queries, judgments)
    audit = query_audit(queries, judgments)
    queries = queries.merge(
        audit[["query_id", "review_status", "expert_reviewed"]],
        on="query_id",
        validate="one_to_one",
    )
    validation = audit.loc[audit.split.eq("validation")]
    assert validation.answerable.any() and (~validation.answerable).any()
    assert set(tools.category) <= set(validation.category)
    split_checks = audit.groupby("split").agg(
        queries=("query_id", "size"),
        families=("family_id", "nunique"),
        answerable_queries=("answerable", "sum"),
        expert_validated_queries=("expert_reviewed", "sum"),
    )
    split_checks["noanswer_queries"] = split_checks.queries - split_checks.answerable_queries
    split_checks["proposed_queries"] = split_checks.queries - split_checks.expert_validated_queries
    split_checks = split_checks.reindex(["train", "validation", "test"])
    split_checks.to_csv(ROOT / "reports/eda_split_checks.csv")
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"font.size": 10, "figure.dpi": 115, "svg.hashsalt": "engineering-tools-eda-v1"}
    )

    tool_counts = tools.category.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.bar(tool_counts.index, tool_counts.values)
    ax.set(title="Инструменты по категориям", ylabel="Количество")
    ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(FIGURES / "01_tool_categories.png")
    plt.close(fig)

    tools = tools.assign(
        ru_words=tools.description_ru.str.split().str.len(),
        en_words=tools.description_en.str.split().str.len(),
    )
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    for category, group in tools.groupby("category", sort=True):
        ax.scatter([category] * len(group), group.ru_words, s=45, alpha=0.7)
    ax.set(title="Длина русскоязычных карточек инструментов", ylabel="Число слов")
    ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(FIGURES / "02_description_lengths.png")
    plt.close(fig)

    q_table = pd.crosstab(queries.category, queries.split).reindex(
        columns=["train", "validation", "test"], fill_value=0
    )
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    q_table.plot.bar(stacked=True, ax=ax)
    ax.set(
        title="Сценарии запросов по категориям и разбиениям",
        xlabel="Категория",
        ylabel="Количество запросов",
    )
    ax.tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(FIGURES / "03_query_coverage.png")
    plt.close(fig)

    label_counts = judgments.relevance.value_counts().reindex([0, 1, 2], fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4.0))
    ax.bar(["0: нет совпадения", "1: частично", "2: напрямую"], label_counts.values)
    ax.set(title="Распределение релевантности инструментов", ylabel="Число пар")
    for i, count in enumerate(label_counts.values):
        ax.text(i, count + 4, str(count), ha="center")
    ax.set_ylim(0, max(label_counts.values) * 1.16)
    fig.tight_layout()
    fig.savefig(FIGURES / "04_relevance_labels.png")
    plt.close(fig)

    positives = (
        judgments.assign(relevant=judgments.relevance > 0)
        .groupby("query_id", as_index=False)
        .relevant.sum()
    )
    positives = queries[["query_id", "split", "family_id"]].merge(positives)
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    levels = [0, 1, 2, 3]
    for split in ["train", "validation", "test"]:
        values = positives.loc[positives.split == split, "relevant"]
        ax.plot(levels, [int((values == n).sum()) for n in levels], marker="o", label=split)
    ax.set(
        xticks=levels,
        title="Число положительно размеченных инструментов на запрос",
        xlabel="Инструментов с меткой > 0",
        ylabel="Запросов",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "05_relevance_per_query.png")
    plt.close(fig)

    queries = queries.assign(words=queries.query_text.str.split().str.len())
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(
        queries.words,
        bins=range(int(queries.words.min()), int(queries.words.max()) + 2),
        align="left",
        edgecolor="white",
    )
    ax.set(title="Длина пользовательских запросов", xlabel="Число слов", ylabel="Запросов")
    fig.tight_layout()
    fig.savefig(FIGURES / "06_query_lengths.png")
    plt.close(fig)

    text = text_diagnostics(tools, queries, judgments)
    sources = document_diagnostics(tools, queries)
    text["queries"] = text["queries"].merge(
        sources["coverage"], on="query_id", validate="one_to_one"
    )
    sources["profiles"].to_csv(ROOT / "reports/eda_documents.csv", index=False)
    text["cards"].to_csv(ROOT / "reports/eda_card_text.csv", index=False)
    text["queries"].to_csv(ROOT / "reports/eda_query_text.csv", index=False)
    text["pair_summary"].to_csv(ROOT / "reports/eda_text_by_label.csv")
    fig, ax = plt.subplots(figsize=(9, 8))
    similarities = text["matrix"].to_numpy(copy=True)
    for i in range(len(tools)):
        similarities[i, i] = float("nan")
    heat = ax.imshow(
        similarities,
        vmin=0,
        vmax=max(float(text["card_pairs"].cosine_ru.max()), 0.01),
        cmap="YlGnBu",
    )
    ax.set(
        xticks=range(len(tools)),
        xticklabels=tools.name,
        yticks=range(len(tools)),
        yticklabels=tools.name,
        title="Сходство русских описаний без названий\nДиагональ скрыта",
    )
    ax.tick_params(axis="x", rotation=90)
    fig.colorbar(heat, ax=ax, shrink=0.8, label="TF-IDF cosine")
    fig.tight_layout()
    save_svg(fig, "07_description_similarity.svg")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    coverage = (
        text["queries"]
        .groupby("split")[["coverage_ru", "coverage_bilingual", "coverage_document"]]
        .mean()
    )
    coverage.reindex(["train", "validation", "test"]).plot.bar(ax=axes[0], rot=0)
    axes[0].set(title="Слова запроса, встречающиеся в каталоге", ylabel="Средняя доля", xlabel="")
    axes[0].legend(["Карточки RU", "RU+EN", "Источники EN"], fontsize=8)
    groups = [
        text["pair_scores"].loc[text["pair_scores"].relevance.eq(label), "coverage"]
        for label in [0, 1, 2]
    ]
    axes[1].boxplot(groups, tick_labels=["0", "1", "2"], showmeans=True)
    axes[1].set(
        title="Покрытие по меткам, train/validation\nСценарии с авторской экспертной проверкой",
        xlabel="Релевантность",
        ylabel="Доля слов запроса в одной карточке",
    )
    fig.tight_layout()
    save_svg(fig, "08_lexical_support.svg")

    profiles = sources["profiles"].sort_values("document_words")
    fig, ax = plt.subplots(figsize=(9, 6.5))
    positions = list(range(len(profiles)))
    ax.scatter(profiles.summary_words, positions, label="RU+EN карточка", color="#24639c")
    ax.scatter(profiles.document_words, positions, label="Исходный документ", color="#159685")
    ax.set(
        xscale="log",
        yticks=positions,
        yticklabels=profiles.name,
        xlabel="Слова по пробелам, логарифмическая шкала",
        title="Объём сохранённых источников и авторских карточек",
    )
    ax.legend()
    fig.tight_layout()
    save_svg(fig, "09_source_document_lengths.svg")

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    split_checks[["answerable_queries", "noanswer_queries"]].plot.bar(
        stacked=True, rot=0, ax=axes[0]
    )
    axes[0].set(title="Запросы с ответом и вне каталога", xlabel="", ylabel="Запросов")
    axes[0].legend(["Есть подходящий инструмент", "Нужен отказ"], fontsize=8)
    split_checks[["expert_validated_queries", "proposed_queries"]].plot.bar(
        stacked=True, rot=0, ax=axes[1]
    )
    axes[1].set(title="Статус первичной проверки автором", xlabel="", ylabel="Запросов")
    axes[1].legend(["Проверено автором-экспертом", "Ожидают проверки"], fontsize=8)
    fig.tight_layout()
    save_svg(fig, "10_validation_readiness.svg")

    return {
        "quality": quality,
        "tools": tools,
        "queries": queries,
        "judgments": judgments,
        "positives": positives,
        "tool_counts": tool_counts,
        "query_counts": q_table,
        "label_counts": label_counts,
        "text_diagnostics": text,
        "documents": sources,
        "query_audit": audit,
        "split_checks": split_checks,
    }


def main() -> None:
    results = make_charts()
    print("Generated 10 EDA charts, source profiles and validation diagnostics")
    print(
        f"Tools: {len(results['tools'])}; queries: {len(results['queries'])}; "
        f"judgments: {len(results['judgments'])}"
    )
    print(f"Missing or duplicate records: {results['quality']}")


if __name__ == "__main__":
    main()
