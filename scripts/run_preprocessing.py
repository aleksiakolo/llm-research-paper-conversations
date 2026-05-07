"""
Preprocessing pipeline:
- Load deduplicated arXiv metadata
- Clean and standardize text fields
- Add sentence counts, keyword flags, and domain-family labels
- Filter incomplete / low-quality records
- Create train/validation/test splits
- Save processed datasets, summary tables, and figures
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import matplotlib.pyplot as plt
import pandas as pd
import yaml

from paper_conversations.preprocessing.splits import create_train_val_test_split
from paper_conversations.preprocessing.text import (
    count_sentences,
    normalize_text_column,
    remove_irrelevant_abstract_markers,
)

CONFIG_PATH = Path("configs/default.yaml")
INPUT_PATH = Path("data/interim/arxiv_papers_deduplicated.csv")


DOMAIN_MAP = {
    "cs.CL": "NLP / Computational Linguistics",
    "cs.CV": "Computer Vision",
    "cs.AI": "Artificial Intelligence",
    "cs.LG": "Machine Learning",
    "cs.IR": "Information Retrieval",
    "cs.SE": "Software Engineering",
    "cs.CR": "Security",
    "cs.HC": "Human-Computer Interaction",
    "cs.CY": "Computers and Society",
}


KEYWORDS = [
    "language model",
    "large language model",
    "llm",
    "transformer",
    "bert",
    "gpt",
    "retrieval",
    "rag",
    "question answering",
    "fine-tuning",
    "fine tuning",
    "embedding",
    "semantic search",
    "scientific",
    "research paper",
]


def load_config(path: Path = CONFIG_PATH) -> dict:
    with path.open("r") as f:
        return yaml.safe_load(f)


def map_domain_label(category: str) -> str:
    """Map arXiv category code to readable project-level domain label."""
    if not isinstance(category, str):
        return "Other"

    if category in DOMAIN_MAP:
        return DOMAIN_MAP[category]

    if category.startswith("cs."):
        return "Other Computer Science"
    if category.startswith("stat."):
        return "Statistics"
    if category.startswith("math."):
        return "Mathematics"
    if category.startswith("q-bio."):
        return "Quantitative Biology"
    if category.startswith("econ."):
        return "Economics"
    if category.startswith("eess."):
        return "Electrical Engineering / Systems"
    if category.startswith("astro-ph.") or category.startswith("cond-mat."):
        return "Physical Sciences"

    return "Other"


def clean_dataset(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean Week 1 dataset and return cleaned data plus row-level audit table."""
    prep_cfg = config["preprocessing"]

    audit_rows = []

    df = df.copy()
    input_rows = len(df)

    # Keep expected columns if present.
    columns_to_keep = [col for col in prep_cfg["columns_to_keep"] if col in df.columns]
    df = df[columns_to_keep].copy()

    # Normalize text columns.
    for col in prep_cfg["text_columns"]:
        if col in df.columns:
            df[col] = normalize_text_column(df[col])

    df["abstract"] = df["abstract"].map(remove_irrelevant_abstract_markers)

    # Recompute basic text statistics.
    df["title_word_count"] = df["title"].str.split().str.len()
    df["abstract_word_count"] = df["abstract"].str.split().str.len()
    df["abstract_sentence_count"] = df["abstract"].map(count_sentences)

    # Add project-specific readable domain label.
    df["domain_label"] = df["primary_category"].map(map_domain_label)

    # Keyword features.
    combined_text = (
        df["title"].fillna("") + " " + df["abstract"].fillna("")
    ).str.lower()
    for keyword in KEYWORDS:
        safe_name = (
            keyword.replace(" ", "_").replace("-", "_").replace("/", "_").lower()
        )
        df[f"kw_{safe_name}"] = combined_text.str.contains(keyword.lower(), regex=False)

    keyword_cols = [col for col in df.columns if col.startswith("kw_")]
    df["num_project_keywords"] = df[keyword_cols].sum(axis=1)

    # Required field filtering.
    required_cols = [col for col in prep_cfg["required_columns"] if col in df.columns]
    missing_required_mask = df[required_cols].isna().any(axis=1)

    # Empty strings also count as missing for title/abstract/category/url.
    for col in ["title", "abstract", "primary_category", "paper_url"]:
        if col in df.columns:
            missing_required_mask |= df[col].astype(str).str.strip().eq("")

    audit_rows.append(
        {
            "step": "input_rows",
            "rows": input_rows,
            "rows_removed": 0,
            "description": "Rows loaded from Week 1 deduplicated dataset.",
        }
    )

    before = len(df)
    df = df.loc[~missing_required_mask].copy()
    audit_rows.append(
        {
            "step": "drop_missing_required",
            "rows": len(df),
            "rows_removed": before - len(df),
            "description": "Removed rows missing required metadata or text fields.",
        }
    )

    before = len(df)
    min_abs = prep_cfg["min_abstract_words"]
    max_abs = prep_cfg["max_abstract_words"]
    min_title = prep_cfg["min_title_words"]

    df = df[
        (df["abstract_word_count"] >= min_abs)
        & (df["abstract_word_count"] <= max_abs)
        & (df["title_word_count"] >= min_title)
    ].copy()

    audit_rows.append(
        {
            "step": "filter_text_length",
            "rows": len(df),
            "rows_removed": before - len(df),
            "description": "Applied title and abstract word-count quality filters.",
        }
    )

    before = len(df)
    df = df.drop_duplicates(subset=["arxiv_id"]).copy()
    audit_rows.append(
        {
            "step": "drop_duplicate_arxiv_ids",
            "rows": len(df),
            "rows_removed": before - len(df),
            "description": "Ensured one row per unique arXiv paper.",
        }
    )

    audit_df = pd.DataFrame(audit_rows)
    return df.reset_index(drop=True), audit_df


def create_tables(
    df: pd.DataFrame, split_df: pd.DataFrame, audit_df: pd.DataFrame
) -> None:
    table_dir = Path("reports/tables/week2")
    table_dir.mkdir(parents=True, exist_ok=True)

    missingness = (
        df.isna()
        .mean()
        .mul(100)
        .round(2)
        .reset_index()
        .rename(columns={"index": "column", 0: "missing_percent"})
        .sort_values("missing_percent", ascending=False)
    )

    domain_counts = (
        df["domain_label"]
        .value_counts()
        .rename_axis("domain_label")
        .reset_index(name="count")
    )

    keyword_cols = [col for col in df.columns if col.startswith("kw_")]
    keyword_summary = (
        df[keyword_cols]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"index": "keyword", 0: "paper_count"})
    )
    keyword_summary["keyword"] = keyword_summary["keyword"].str.replace(
        "kw_", "", regex=False
    )

    split_counts = (
        split_df["split"].value_counts().rename_axis("split").reset_index(name="count")
    )

    split_domain_counts = (
        split_df.groupby(["split", "domain_label"])
        .size()
        .reset_index(name="count")
        .sort_values(["split", "count"], ascending=[True, False])
    )

    text_stats = (
        df[
            [
                "title_word_count",
                "abstract_word_count",
                "abstract_sentence_count",
                "num_authors",
            ]
        ]
        .describe()
        .round(2)
    )

    audit_df.to_csv(table_dir / "cleaning_audit.csv", index=False)
    missingness.to_csv(table_dir / "missingness_after_cleaning.csv", index=False)
    domain_counts.to_csv(table_dir / "domain_label_counts.csv", index=False)
    keyword_summary.to_csv(table_dir / "keyword_summary.csv", index=False)
    split_counts.to_csv(table_dir / "split_counts.csv", index=False)
    split_domain_counts.to_csv(table_dir / "split_domain_counts.csv", index=False)
    text_stats.to_csv(table_dir / "text_statistics.csv")

    print(f"Saved Week 2 tables to {table_dir}")


def create_figures(df: pd.DataFrame, split_df: pd.DataFrame) -> None:
    fig_dir = Path("reports/figures/week2")
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Cleaning retained rows happens in audit table, not plot.

    # Figure 1: readable domain labels
    domain_counts = df["domain_label"].value_counts().head(12).sort_values()
    plt.figure(figsize=(10, 6))
    domain_counts.plot(kind="barh")
    plt.title("Readable Domain Labels After Week 2 Cleaning")
    plt.xlabel("Number of Papers")
    plt.ylabel("Domain Label")
    plt.tight_layout()
    plt.savefig(fig_dir / "domain_labels_after_cleaning.png", dpi=200)
    plt.close()

    # Figure 2: abstract sentence count distribution
    plt.figure(figsize=(9, 5))
    df["abstract_sentence_count"].plot(kind="hist", bins=20)
    plt.title("Distribution of Abstract Sentence Counts")
    plt.xlabel("Number of Sentences")
    plt.ylabel("Number of Papers")
    plt.tight_layout()
    plt.savefig(fig_dir / "abstract_sentence_count_distribution.png", dpi=200)
    plt.close()

    # Figure 3: project keyword coverage
    keyword_cols = [col for col in df.columns if col.startswith("kw_")]
    keyword_counts = df[keyword_cols].sum().sort_values(ascending=False).head(12)
    keyword_counts.index = keyword_counts.index.str.replace("kw_", "", regex=False)
    keyword_counts = keyword_counts.sort_values()

    plt.figure(figsize=(10, 6))
    keyword_counts.plot(kind="barh")
    plt.title("Most Common Project-Relevant Keywords")
    plt.xlabel("Number of Papers")
    plt.ylabel("Keyword")
    plt.tight_layout()
    plt.savefig(fig_dir / "project_keyword_coverage.png", dpi=200)
    plt.close()

    # Figure 4: train/val/test split sizes
    split_counts = (
        split_df["split"].value_counts().reindex(["train", "validation", "test"])
    )
    plt.figure(figsize=(7, 5))
    split_counts.plot(kind="bar")
    plt.title("Train / Validation / Test Split Sizes")
    plt.xlabel("Split")
    plt.ylabel("Number of Papers")
    plt.tight_layout()
    plt.savefig(fig_dir / "split_sizes.png", dpi=200)
    plt.close()

    print(f"Saved Week 2 figures to {fig_dir}")


def save_week2_notes() -> None:
    report_dir = Path("reports/weekly")
    report_dir.mkdir(parents=True, exist_ok=True)

    notes = """# Week 2 Notes: Data Preprocessing and Understanding

Week 2 focused on transforming the initial arXiv metadata collection into a cleaner and more analysis-ready dataset.

The preprocessing pipeline normalized title and abstract text, removed small metadata artifacts, recalculated word counts, estimated sentence counts, added readable domain labels, and created keyword indicators related to language models, retrieval, question answering, and fine-tuning.

The cleaning step removed records with missing required fields and filtered papers with abstracts that were too short or unusually long for the initial abstract-level retrieval setting. Since this stage uses arXiv abstracts rather than full PDF text, full-section removal such as references and acknowledgments is deferred to a later full-text extraction stage.

The final output includes a cleaned dataset, train/validation/test splits, preprocessing audit tables, keyword summaries, domain summaries, and visualizations. These outputs prepare the project for Week 3, where the cleaned abstracts can be embedded and used in a semantic retrieval baseline.
"""
    (report_dir / "week2_preprocessing_notes.md").write_text(notes)


def main() -> None:
    config = load_config()

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {INPUT_PATH}. Run scripts/run_week1.py first."
        )

    processed_dir = Path(config["data"]["processed_dir"])
    interim_dir = Path(config["data"]["interim_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(INPUT_PATH)

    cleaned_df, audit_df = clean_dataset(raw_df, config)

    split_df = create_train_val_test_split(
        cleaned_df,
        train_size=config["preprocessing"]["train_size"],
        val_size=config["preprocessing"]["val_size"],
        test_size=config["preprocessing"]["test_size"],
        stratify_col="domain_label",
        random_seed=config["preprocessing"]["random_seed"],
    )

    cleaned_path = processed_dir / "papers_cleaned.csv"
    split_path = processed_dir / "papers_train_val_test.csv"

    cleaned_df.to_csv(cleaned_path, index=False)
    split_df.to_csv(split_path, index=False)

    # Also save separate split files.
    for split_name in ["train", "validation", "test"]:
        split_df[split_df["split"] == split_name].to_csv(
            processed_dir / f"papers_{split_name}.csv",
            index=False,
        )

    create_tables(cleaned_df, split_df, audit_df)
    create_figures(cleaned_df, split_df)
    save_week2_notes()

    print()
    print("Preprocessing complete.")
    print(f"Cleaned papers: {len(cleaned_df)}")
    print(f"Split dataset rows: {len(split_df)}")
    print(f"Saved cleaned data to: {cleaned_path}")
    print(f"Saved split data to: {split_path}")


if __name__ == "__main__":
    main()
