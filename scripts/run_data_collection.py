"""
Pipeline:
- Collect research paper metadata from arXiv
- Save raw and deduplicated datasets
- Create summary tables
- Create Week 1 EDA figures
- Save a small artifact index for the report
"""

from __future__ import annotations

import time
from pathlib import Path
from urllib.parse import urlencode

import feedparser
import matplotlib.pyplot as plt
import pandas as pd
import requests
import yaml

CONFIG_PATH = Path("configs/default.yaml")


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Load project YAML config."""
    with path.open("r") as f:
        return yaml.safe_load(f)


def clean_text(text: str) -> str:
    """Normalize whitespace in a text field."""
    if text is None:
        return ""
    return " ".join(str(text).replace("\n", " ").split())


def collect_arxiv_query(query: str, max_results: int = 40) -> pd.DataFrame:
    """
    Collect arXiv paper metadata for a single query.

    The arXiv API returns Atom XML. We parse title, abstract, authors,
    categories, publication date, and paper links.
    """
    base_url = "https://export.arxiv.org/api/query?"
    params = {
        "search_query": f'all:"{query}"',
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }

    url = base_url + urlencode(params)
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    feed = feedparser.parse(response.text)
    rows = []

    for entry in feed.entries:
        arxiv_id = entry.id.split("/abs/")[-1]

        categories = []
        if hasattr(entry, "tags"):
            categories = [tag["term"] for tag in entry.tags]

        authors = []
        if hasattr(entry, "authors"):
            authors = [author["name"] for author in entry.authors]

        pdf_url = ""
        paper_url = entry.get("link", "")
        for link in entry.get("links", []):
            if link.get("type") == "application/pdf":
                pdf_url = link.get("href", "")

        abstract = clean_text(entry.get("summary", ""))
        title = clean_text(entry.get("title", ""))

        rows.append(
            {
                "arxiv_id": arxiv_id,
                "query": query,
                "title": title,
                "abstract": abstract,
                "authors": "; ".join(authors),
                "published": entry.get("published", ""),
                "updated": entry.get("updated", ""),
                "year": pd.to_datetime(
                    entry.get("published", ""), errors="coerce"
                ).year,
                "primary_category": categories[0] if categories else "",
                "categories": "; ".join(categories),
                "paper_url": paper_url,
                "pdf_url": pdf_url,
                "abstract_word_count": len(abstract.split()),
                "title_word_count": len(title.split()),
                "num_authors": len(authors),
            }
        )

    return pd.DataFrame(rows)


def collect_arxiv_dataset(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect and deduplicate arXiv metadata across configured queries."""
    queries = config["arxiv"]["search_queries"]
    max_results = int(config["arxiv"]["max_results_per_query"])

    all_frames = []
    for query in queries:
        print(f"Collecting arXiv papers for query: {query}")
        df_query = collect_arxiv_query(query, max_results=max_results)
        all_frames.append(df_query)

        # Be polite to the arXiv API.
        time.sleep(1.0)

    raw_df = pd.concat(all_frames, ignore_index=True)

    # Deduplicate by arXiv ID, but preserve all matched queries.
    query_matches = (
        raw_df.groupby("arxiv_id")["query"]
        .apply(lambda x: "; ".join(sorted(set(x))))
        .reset_index()
        .rename(columns={"query": "matched_queries"})
    )

    dedup_df = (
        raw_df.drop_duplicates(subset=["arxiv_id"])
        .drop(columns=["query"])
        .merge(query_matches, on="arxiv_id", how="left")
        .sort_values(["year", "published"], ascending=False)
        .reset_index(drop=True)
    )

    return raw_df, dedup_df


def save_tables(raw_df: pd.DataFrame, dedup_df: pd.DataFrame) -> None:
    """Save Week 1 summary tables."""
    table_dir = Path("reports/tables/week1")
    table_dir.mkdir(parents=True, exist_ok=True)

    collection_summary = pd.DataFrame(
        [
            {"metric": "raw_query_matches", "value": len(raw_df)},
            {"metric": "unique_papers", "value": len(dedup_df)},
            {
                "metric": "unique_primary_categories",
                "value": dedup_df["primary_category"].nunique(),
            },
            {"metric": "earliest_year", "value": int(dedup_df["year"].min())},
            {"metric": "latest_year", "value": int(dedup_df["year"].max())},
            {
                "metric": "mean_abstract_word_count",
                "value": round(dedup_df["abstract_word_count"].mean(), 2),
            },
            {
                "metric": "median_abstract_word_count",
                "value": round(dedup_df["abstract_word_count"].median(), 2),
            },
        ]
    )

    top_categories = (
        dedup_df["primary_category"]
        .value_counts()
        .rename_axis("primary_category")
        .reset_index(name="count")
    )

    year_counts = (
        dedup_df["year"]
        .value_counts()
        .sort_index()
        .rename_axis("year")
        .reset_index(name="count")
    )

    query_counts = (
        raw_df["query"]
        .value_counts()
        .rename_axis("query")
        .reset_index(name="raw_matches")
    )

    collection_summary.to_csv(table_dir / "collection_summary.csv", index=False)
    top_categories.to_csv(table_dir / "top_categories.csv", index=False)
    year_counts.to_csv(table_dir / "papers_by_year.csv", index=False)
    query_counts.to_csv(table_dir / "query_source_counts.csv", index=False)

    print(f"Saved Week 1 tables to {table_dir}")


def save_figures(raw_df: pd.DataFrame, dedup_df: pd.DataFrame) -> None:
    """Create Week 1 EDA figures."""
    fig_dir = Path("reports/figures/week1")
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Top categories
    top_categories = dedup_df["primary_category"].value_counts().head(12).sort_values()
    plt.figure(figsize=(9, 6))
    top_categories.plot(kind="barh")
    plt.title("Top arXiv Primary Categories in Collected Dataset")
    plt.xlabel("Number of Papers")
    plt.ylabel("Primary Category")
    plt.tight_layout()
    plt.savefig(fig_dir / "top_categories.png", dpi=200)
    plt.close()

    # Figure 2: Papers by year
    year_counts = dedup_df["year"].value_counts().sort_index()
    plt.figure(figsize=(9, 5))
    year_counts.plot(kind="bar")
    plt.title("Collected Papers by Publication Year")
    plt.xlabel("Publication Year")
    plt.ylabel("Number of Papers")
    plt.tight_layout()
    plt.savefig(fig_dir / "papers_by_year.png", dpi=200)
    plt.close()

    # Figure 3: Abstract length distribution
    plt.figure(figsize=(9, 5))
    dedup_df["abstract_word_count"].dropna().plot(kind="hist", bins=25)
    plt.title("Distribution of Abstract Word Counts")
    plt.xlabel("Abstract Word Count")
    plt.ylabel("Number of Papers")
    plt.tight_layout()
    plt.savefig(fig_dir / "abstract_word_count_distribution.png", dpi=200)
    plt.close()

    # Figure 4: Query source counts
    query_counts = raw_df["query"].value_counts().sort_values()
    plt.figure(figsize=(9, 5))
    query_counts.plot(kind="barh")
    plt.title("Raw arXiv Matches by Search Query")
    plt.xlabel("Number of Raw Matches")
    plt.ylabel("Search Query")
    plt.tight_layout()
    plt.savefig(fig_dir / "query_source_counts.png", dpi=200)
    plt.close()

    print(f"Saved Week 1 figures to {fig_dir}")


def save_research_memo() -> None:
    """Save a Week 1 research memo that can be reused in the report."""
    report_dir = Path("reports/weekly")
    report_dir.mkdir(parents=True, exist_ok=True)

    memo = """# Week 1 Research Memo: Language Models for Research Paper Conversations

## Objective

The goal of this project is to build a system that helps users ask natural-language questions about research papers and receive useful, grounded answers. The project starts with research paper metadata and abstracts, then gradually moves toward preprocessing, retrieval, and eventually retrieval-augmented generation or fine-tuning.

## Literature Review Summary

The foundation of the project is the Transformer architecture, which replaced recurrent and convolutional sequence models with attention-based modeling. This architecture made it easier to train large models in parallel and became the basis for later language models.

BERT-style models demonstrated the value of bidirectional pretraining for language understanding tasks. This is useful for research paper understanding because many tasks require semantic matching, classification, and representation learning rather than only text generation.

GPT-style models demonstrated that large autoregressive language models can perform many tasks from prompts and examples. This motivates using LLMs to generate paper summaries, answer questions, and create synthetic conversational data.

Retrieval-Augmented Generation is especially relevant for this project because research papers are long and factual. Instead of relying only on the model's internal parameters, a RAG system retrieves relevant paper passages and conditions the generated answer on that retrieved context.

Dense retrieval is also important because keyword overlap is often insufficient for scientific questions. Semantic embedding models can retrieve papers or passages that are conceptually related to a query even when the exact words differ.

Parameter-efficient fine-tuning methods such as LoRA are relevant as a later extension. Full fine-tuning of large models can be expensive, but LoRA makes adaptation more practical by training only a small number of additional parameters.

## Design Decision

For this project, the first implementation should be RAG-first rather than fine-tuning-first. RAG is more feasible within limited compute and provides stronger grounding because the system can cite or retrieve specific papers/passages. Fine-tuning can be added later if the project collects enough high-quality question-answer conversations.

## Week 1 Outcome

Week 1 focused on understanding the research space and collecting an initial dataset from arXiv. The collected dataset includes paper titles, abstracts, authors, publication years, categories, URLs, and query matches. Initial exploratory analysis examines topic coverage, publication-year distribution, search-query coverage, and abstract length distribution.

## Implications for Week 2

Week 2 should clean and standardize this dataset, remove incomplete records, create train/validation/test splits, and convert abstracts into smaller retrievable units. The main goal is to prepare a clean dataset that can support retrieval experiments in Week 3.
"""

    (report_dir / "week1_research_memo.md").write_text(memo)


def save_artifact_index() -> None:
    """Create an index of Week 1 outputs for easy report writing."""
    report_dir = Path("reports/weekly")
    report_dir.mkdir(parents=True, exist_ok=True)

    index = """# Week 1 Artifact Index

## Data Files

- `data/raw/arxiv/arxiv_papers_raw.csv`
- `data/interim/arxiv_papers_deduplicated.csv`

## Tables

- `reports/tables/week1/collection_summary.csv`
- `reports/tables/week1/top_categories.csv`
- `reports/tables/week1/papers_by_year.csv`
- `reports/tables/week1/query_source_counts.csv`

## Figures

- `reports/figures/week1/top_categories.png`
- `reports/figures/week1/papers_by_year.png`
- `reports/figures/week1/abstract_word_count_distribution.png`
- `reports/figures/week1/query_source_counts.png`

## Written Notes

- `reports/weekly/week1_research_memo.md`
"""
    (report_dir / "week1_artifact_index.md").write_text(index)


def main() -> None:
    config = load_config()

    raw_dir = Path(config["data"]["raw_dir"])
    interim_dir = Path(config["data"]["interim_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)

    raw_df, dedup_df = collect_arxiv_dataset(config)

    raw_path = raw_dir / "arxiv_papers_raw.csv"
    dedup_path = interim_dir / "arxiv_papers_deduplicated.csv"

    raw_df.to_csv(raw_path, index=False)
    dedup_df.to_csv(dedup_path, index=False)

    save_tables(raw_df, dedup_df)
    save_figures(raw_df, dedup_df)
    save_research_memo()
    save_artifact_index()

    print()
    print("Data collection complete.")
    print(f"Raw rows: {len(raw_df)}")
    print(f"Unique papers: {len(dedup_df)}")
    print(f"Saved raw data to: {raw_path}")
    print(f"Saved deduplicated data to: {dedup_path}")
    print("Saved figures, tables, and Week 1 memo.")


if __name__ == "__main__":
    main()
