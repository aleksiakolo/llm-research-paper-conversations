# Fine-Tuning Language Models for Research Paper Conversations

This project builds a reproducible NLP pipeline for creating research-paper conversation datasets. The goal is to explore how language models can support question answering, summarization, and retrieval over research papers.

The project is organized as a staged workflow across three weeks:

- **Week 1:** Domain understanding and research paper data collection
- **Week 2:** Data preprocessing, metadata analysis, and train/validation/test split creation
- **Week 3:** Retrieval baseline and prototype research-paper conversation system

## Project Objective

Research papers are long, technical, and difficult to search manually. This project investigates how language models and retrieval-based systems can help users ask questions about papers and receive grounded responses based on paper titles, abstracts, metadata, and extracted text.

## Repository Structure

```text
configs/                 # YAML configuration files
data/raw/                # Raw collected paper metadata and documents
data/interim/            # Intermediate cleaned files
data/processed/          # Final processed datasets and splits
notebooks/               # Week-by-week analysis notebooks
reports/figures/         # Saved visualizations
reports/tables/          # Saved summary tables
reports/weekly/          # Weekly written reports
src/paper_conversations/ # Reusable source code
tests/                   # Unit tests
````

## Planned Workflow

### Week 1 — Domain Understanding and Data Collection

* Review language models, fine-tuning, and retrieval-augmented generation.
* Collect research paper metadata from arXiv.
* Build an initial dataset containing titles, abstracts, authors, categories, and publication dates.
* Analyze dataset coverage across topics and paper lengths.

### Week 2 — Data Preprocessing and Dataset Construction

* Clean and standardize paper metadata.
* Remove duplicates and incomplete records.
* Tokenize abstracts into sentence- and paragraph-level units.
* Create train, validation, and test splits.
* Produce summary statistics and preprocessing diagnostics.

### Week 3 — Retrieval and Conversation Prototype

* Embed paper abstracts using a sentence-transformer model.
* Build a simple semantic retrieval baseline.
* Retrieve relevant papers/passages for user questions.
* Create example research-paper conversations.
* Evaluate retrieval behavior qualitatively and quantitatively.

## Setup

```bash
python3 -m venv .llm
source .llm/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"
```

## Outputs

The project will produce:

* Collected research paper metadata
* Cleaned and processed paper dataset
* Train/validation/test splits
* Exploratory figures and tables
* Retrieval baseline outputs
* Weekly progress reports
