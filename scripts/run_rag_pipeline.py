"""
RAG integration pipeline:
- Select a retrieval-first model strategy
- Build a lightweight vector retrieval baseline using TF-IDF + cosine similarity
- Retrieve relevant paper abstracts for natural-language queries
- Generate simple grounded RAG-style responses from retrieved papers
- Create synthetic conversation examples for later fine-tuning
- Save project-level figures, tables, and notes
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CONFIG_PATH = Path("configs/default.yaml")
INPUT_PATH = Path("data/processed/papers_train_val_test.csv")


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Load project configuration."""
    with path.open("r") as f:
        return yaml.safe_load(f)


def normalize_text(text: str) -> str:
    """Normalize whitespace in text fields."""
    if pd.isna(text):
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def first_n_sentences(text: str, n: int = 2) -> str:
    """Extract the first n approximate sentences from a text string."""
    text = normalize_text(text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [sentence.strip() for sentence in sentences if sentence.strip()]
    return " ".join(sentences[:n])


def build_retrieval_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the text corpus used for retrieval.

    Each paper is represented using title, abstract, and readable domain label.
    """
    corpus = df.copy()

    corpus["title"] = corpus["title"].map(normalize_text)
    corpus["abstract"] = corpus["abstract"].map(normalize_text)

    corpus["retrieval_text"] = (
        "Title: "
        + corpus["title"]
        + "\nAbstract: "
        + corpus["abstract"]
        + "\nDomain: "
        + corpus["domain_label"].fillna("")
    )

    corpus["doc_id"] = ["doc_" + str(i).zfill(4) for i in range(len(corpus))]

    return corpus


def fit_tfidf_retriever(corpus: pd.DataFrame, config: dict):
    """Fit a TF-IDF retriever over the retrieval corpus."""
    retrieval_cfg = config["rag_pipeline"]["retrieval"]

    ngram_range = tuple(retrieval_cfg.get("ngram_range", [1, 2]))

    vectorizer = TfidfVectorizer(
        max_features=int(retrieval_cfg.get("max_features", 8000)),
        ngram_range=ngram_range,
        stop_words="english",
    )

    matrix = vectorizer.fit_transform(corpus["retrieval_text"].fillna(""))
    return vectorizer, matrix


def retrieve(
    query: str,
    corpus: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    matrix,
    top_k: int = 5,
) -> pd.DataFrame:
    """Retrieve top-k papers for a natural-language query."""
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, matrix).flatten()

    top_indices = scores.argsort()[::-1][:top_k]

    rows = []
    for rank, idx in enumerate(top_indices, start=1):
        paper = corpus.iloc[idx]

        rows.append(
            {
                "rank": rank,
                "doc_id": paper["doc_id"],
                "arxiv_id": paper["arxiv_id"],
                "title": paper["title"],
                "domain_label": paper.get("domain_label", ""),
                "primary_category": paper.get("primary_category", ""),
                "score": float(scores[idx]),
                "paper_url": paper.get("paper_url", ""),
                "abstract_preview": first_n_sentences(paper["abstract"], n=2),
            }
        )

    return pd.DataFrame(rows)


def keyword_hit(text: str, expected_keywords: list[str]) -> bool:
    """
    Heuristic relevance check.

    This is not a final retrieval metric. It is a lightweight diagnostic to check
    whether retrieved titles/abstract previews contain query-relevant concepts.
    """
    text_lower = normalize_text(text).lower()
    return any(keyword.lower() in text_lower for keyword in expected_keywords)


def evaluate_retrieval(
    queries: list[dict],
    corpus: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    matrix,
    top_k: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run retrieval for demo queries and compute lightweight diagnostics."""
    all_results = []
    eval_rows = []

    for q in queries:
        query_id = q["query_id"]
        query_text = q["query"]
        expected_keywords = q.get("expected_keywords", [])

        results = retrieve(query_text, corpus, vectorizer, matrix, top_k=top_k)
        results["query_id"] = query_id
        results["query"] = query_text
        results["expected_keywords"] = "; ".join(expected_keywords)

        results["heuristic_relevant"] = results.apply(
            lambda row: keyword_hit(
                row["title"] + " " + row["abstract_preview"],
                expected_keywords,
            ),
            axis=1,
        )

        all_results.append(results)

        eval_rows.append(
            {
                "query_id": query_id,
                "query": query_text,
                "top_1_score": round(float(results.iloc[0]["score"]), 4),
                "mean_top_k_score": round(float(results["score"].mean()), 4),
                "hit_at_1": bool(results.head(1)["heuristic_relevant"].any()),
                "hit_at_3": bool(results.head(3)["heuristic_relevant"].any()),
                f"hit_at_{top_k}": bool(results["heuristic_relevant"].any()),
                "num_relevant_in_top_k": int(results["heuristic_relevant"].sum()),
            }
        )

    retrieval_results = pd.concat(all_results, ignore_index=True)
    retrieval_eval = pd.DataFrame(eval_rows)

    return retrieval_results, retrieval_eval


def build_rag_answer(query: str, retrieved_df: pd.DataFrame) -> str:
    """
    Build a simple grounded response from retrieved paper abstracts.

    This is intentionally template-based so that the first RAG prototype is
    reproducible and does not rely on unsupported model memory.
    """
    top_papers = retrieved_df.head(3)

    paper_summaries = []
    for _, row in top_papers.iterrows():
        paper_summaries.append(
            f"- {row['title']} ({row['arxiv_id']}): {row['abstract_preview']}"
        )

    answer = (
        f"Question: {query}\n\n"
        "Grounded answer:\n"
        "Based on the retrieved papers, the relevant research appears to focus on "
        "methods and applications connected to the query. The response below is "
        "constructed from retrieved paper metadata and abstracts rather than from "
        "unsupported model memory.\n\n"
        "Most relevant retrieved papers:\n" + "\n".join(paper_summaries) + "\n\n"
        "Interpretation:\n"
        "This is a retrieval-grounded prototype response. A later version of the "
        "system could replace this template with an LLM generator conditioned on "
        "the retrieved paper passages."
    )

    return answer


def create_rag_demos(retrieval_results: pd.DataFrame) -> pd.DataFrame:
    """Create demo RAG outputs for each query."""
    demo_rows = []

    for query_id, group in retrieval_results.groupby("query_id"):
        group = group.sort_values("rank")
        query = group["query"].iloc[0]
        answer = build_rag_answer(query, group)

        demo_rows.append(
            {
                "query_id": query_id,
                "query": query,
                "generated_answer": answer,
                "top_retrieved_titles": " | ".join(group.head(3)["title"]),
                "top_retrieved_arxiv_ids": " | ".join(group.head(3)["arxiv_id"]),
            }
        )

    return pd.DataFrame(demo_rows)


def make_conversation_example(row: pd.Series) -> dict:
    """
    Create one synthetic conversation-style example from a paper abstract.

    These examples are preparation data for later fine-tuning experiments.
    """
    user_question = f"What is the main idea of the paper titled '{row['title']}'?"

    assistant_answer = (
        f"The paper '{row['title']}' focuses on the following idea: "
        f"{first_n_sentences(row['abstract'], n=2)}"
    )

    return {
        "arxiv_id": row["arxiv_id"],
        "split": row["split"],
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a research assistant that answers questions about "
                    "research papers using only the provided paper metadata and abstract."
                ),
            },
            {
                "role": "user",
                "content": user_question,
            },
            {
                "role": "assistant",
                "content": assistant_answer,
            },
        ],
    }


def save_jsonl(records: list[dict], path: Path) -> None:
    """Save records to JSONL."""
    with path.open("w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def create_fine_tuning_examples(corpus: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Create synthetic conversation examples for train/validation/test splits."""
    processed_dir = Path("data/processed")
    limits = config["rag_pipeline"]["fine_tuning_data"]["max_examples_per_split"]

    all_records = []

    for split_name, max_examples in limits.items():
        split_df = corpus[corpus["split"] == split_name].head(int(max_examples))
        records = [make_conversation_example(row) for _, row in split_df.iterrows()]

        output_path = processed_dir / f"conversation_examples_{split_name}.jsonl"
        save_jsonl(records, output_path)

        all_records.extend(records)

    summary_rows = []
    for split_name in limits:
        summary_rows.append(
            {
                "split": split_name,
                "num_examples": sum(
                    record["split"] == split_name for record in all_records
                ),
                "output_file": f"data/processed/conversation_examples_{split_name}.jsonl",
            }
        )

    return pd.DataFrame(summary_rows)


def save_model_selection_table(config: dict) -> pd.DataFrame:
    """Save model selection and future modeling plan."""
    model_cfg = config["rag_pipeline"]["model_selection"]

    rows = [
        {
            "component": "Retrieval baseline",
            "model_or_method": model_cfg["selected_retrieval_model"],
            "status": "Implemented",
            "reasoning": (
                "Fast, local, reproducible baseline that avoids external model downloads "
                "and gives interpretable cosine similarity scores."
            ),
        },
        {
            "component": "Semantic embedding model",
            "model_or_method": model_cfg["future_embedding_model"],
            "status": "Planned",
            "reasoning": (
                "A compact sentence-transformer model can improve semantic retrieval "
                "beyond keyword overlap."
            ),
        },
        {
            "component": "Generation model",
            "model_or_method": model_cfg["future_generation_model"],
            "status": "Planned",
            "reasoning": (
                "A small instruction-tuned model is suitable for local prototyping of "
                "grounded answer generation."
            ),
        },
        {
            "component": "Fine-tuning method",
            "model_or_method": model_cfg["future_finetuning_method"],
            "status": "Planned",
            "reasoning": (
                "Parameter-efficient fine-tuning is more feasible than full LLM "
                "fine-tuning for this project."
            ),
        },
    ]

    return pd.DataFrame(rows)


def create_figures(
    retrieval_results: pd.DataFrame,
    retrieval_eval: pd.DataFrame,
    conversation_summary: pd.DataFrame,
) -> None:
    """Create RAG/retrieval figures."""
    fig_dir = Path("reports/figures/rag")
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    retrieval_results["score"].plot(kind="hist", bins=15)
    plt.title("Distribution of Retrieval Similarity Scores")
    plt.xlabel("Cosine Similarity Score")
    plt.ylabel("Retrieved Results")
    plt.tight_layout()
    plt.savefig(fig_dir / "retrieval_score_distribution.png", dpi=200)
    plt.close()

    top_scores = retrieval_eval.sort_values("top_1_score")
    plt.figure(figsize=(9, 5))
    plt.barh(top_scores["query_id"], top_scores["top_1_score"])
    plt.title("Top-1 Retrieval Score by Demo Query")
    plt.xlabel("Top-1 Cosine Similarity")
    plt.ylabel("Query ID")
    plt.tight_layout()
    plt.savefig(fig_dir / "top1_score_by_query.png", dpi=200)
    plt.close()

    domain_counts = (
        retrieval_results["domain_label"].value_counts().head(10).sort_values()
    )

    plt.figure(figsize=(9, 5))
    domain_counts.plot(kind="barh")
    plt.title("Most Common Domains Among Retrieved Papers")
    plt.xlabel("Number of Retrieved Papers")
    plt.ylabel("Domain Label")
    plt.tight_layout()
    plt.savefig(fig_dir / "retrieved_domain_distribution.png", dpi=200)
    plt.close()

    conv_summary = conversation_summary.set_index("split")["num_examples"]
    plt.figure(figsize=(7, 5))
    conv_summary.plot(kind="bar")
    plt.title("Generated Conversation Examples by Split")
    plt.xlabel("Split")
    plt.ylabel("Number of Conversation Examples")
    plt.tight_layout()
    plt.savefig(fig_dir / "conversation_examples_by_split.png", dpi=200)
    plt.close()


def save_rag_notes() -> None:
    """Save project-level notes for the RAG integration stage."""
    report_dir = Path("reports/notes")
    report_dir.mkdir(parents=True, exist_ok=True)

    notes = """# RAG Integration and Fine-Tuning Preparation Notes

This stage moves the project from a cleaned research-paper dataset to a first retrieval-augmented prototype.

The main design decision is to implement retrieval-augmented generation before full fine-tuning. Full language-model fine-tuning is deferred because the project does not yet have enough high-quality human-written conversation data. Instead, the pipeline creates synthetic conversation-style examples from paper abstracts, which can support later fine-tuning experiments.

The implemented retrieval baseline uses TF-IDF vectors and cosine similarity over paper titles, abstracts, and readable domain labels. This provides a lightweight vector-search baseline that can run locally and produce interpretable retrieval scores.

The RAG prototype retrieves the top papers for each natural-language query and generates a grounded template answer using only retrieved paper metadata and abstracts. This gives the project an end-to-end retrieval-to-answer workflow without relying on unsupported model memory.

The outputs include a retrieval corpus, retrieval results, retrieval evaluation metrics, RAG demo outputs, synthetic conversation examples, model selection notes, and visual diagnostics.
"""

    (report_dir / "rag_integration_notes.md").write_text(notes)


def main() -> None:
    config = load_config()

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {INPUT_PATH}. Run preprocessing first."
        )

    table_dir = Path("reports/tables/rag")
    fig_dir = Path("reports/figures/rag")
    processed_dir = Path("data/processed")

    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)
    corpus = build_retrieval_corpus(df)

    corpus_path = processed_dir / "papers_retrieval_corpus.csv"
    corpus.to_csv(corpus_path, index=False)

    vectorizer, matrix = fit_tfidf_retriever(corpus, config)

    top_k = int(config["rag_pipeline"]["retrieval"]["top_k"])
    queries = config["rag_pipeline"]["demo_queries"]

    retrieval_results, retrieval_eval = evaluate_retrieval(
        queries=queries,
        corpus=corpus,
        vectorizer=vectorizer,
        matrix=matrix,
        top_k=top_k,
    )

    rag_demos = create_rag_demos(retrieval_results)
    conversation_summary = create_fine_tuning_examples(corpus, config)
    model_selection = save_model_selection_table(config)

    retrieval_results.to_csv(table_dir / "retrieval_results_topk.csv", index=False)
    retrieval_eval.to_csv(table_dir / "retrieval_evaluation_summary.csv", index=False)
    rag_demos.to_csv(table_dir / "rag_demo_outputs.csv", index=False)
    conversation_summary.to_csv(
        table_dir / "conversation_example_summary.csv", index=False
    )
    model_selection.to_csv(table_dir / "model_selection_summary.csv", index=False)

    create_figures(retrieval_results, retrieval_eval, conversation_summary)
    save_rag_notes()

    print()
    print("RAG pipeline complete.")
    print(f"Retrieval corpus rows: {len(corpus)}")
    print(f"Demo queries evaluated: {len(queries)}")
    print(f"Saved retrieval corpus to: {corpus_path}")
    print(f"Saved RAG tables to: {table_dir}")
    print(f"Saved RAG figures to: {fig_dir}")


if __name__ == "__main__":
    main()
