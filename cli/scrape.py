"""
cli/scrape.py
=============
Populate a knowledge base from the web.

Why it exists:
    Two scrape targets, selected by --kb:

      - `ophthalmology` (default): harvest a medical + insurance/prior-auth corpus
        from trusted public sources (Wikipedia plain-text extracts + arXiv
        abstracts) as ".txt" files into data/ophthalmology/, ready for the
        text-ingestion indexer. This is the clinical knowledge base.
      - `papers`: download real arXiv research PDFs into data/papers/ (the
        original research-comparison corpus).

    The prior-auth KB is populated by hand (drop PDFs into data/prior_auth/).

Usage:
    python cli/scrape.py                              # ophthalmology web corpus
    python cli/scrape.py --kb ophthalmology --n 6     # cap arXiv abstracts/query
    python cli/scrape.py --kb papers --n 5            # arXiv PDFs (research KB)
    python cli/scrape.py --kb papers --query "retrieval augmented generation"
"""

import argparse
import sys

# Run from the repo root so "from src...." imports resolve.
sys.path.insert(0, ".")

from src.config import load_config


def _scrape_ophthalmology(config, max_per_query: int, queries) -> None:
    """Harvest the medical + insurance corpus into data/ophthalmology/."""
    from src.scraper.web_scraper import MEDICAL_ARXIV_QUERIES, scrape_medical_corpus

    out_dir = config.data.ophthalmology_dir
    arxiv_queries = queries if queries else MEDICAL_ARXIV_QUERIES
    written = scrape_medical_corpus(out_dir, arxiv_queries, max_per_query)
    print("")
    print(f"Summary: {len(written)} source files in {out_dir}.")
    print("Next: OMP_NUM_THREADS=1 python cli/build_index.py --kb ophthalmology --rebuild")


def _scrape_papers(config, max_per_query: int, queries) -> None:
    """Download arXiv research PDFs into data/papers/."""
    from src.scraper.arxiv_scraper import scrape_papers

    queries = queries if queries else config.data.arxiv_queries
    output_dir = config.data.papers_dir
    print(f"Scraping {len(queries)} queries, up to {max_per_query} papers each -> {output_dir}")
    paths = scrape_papers(queries, max_per_query, output_dir)
    print("")
    print(f"Summary: {output_dir} gained {len(paths)} new files this run.")
    print("Next: OMP_NUM_THREADS=1 python cli/build_index.py --kb papers --rebuild")


def main() -> None:
    """Parse args and dispatch to the right scrape target."""
    parser = argparse.ArgumentParser(description="Scrape a knowledge base from the web.")
    parser.add_argument("--config", default="config/base.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--kb",
        choices=["ophthalmology", "papers"],
        default="ophthalmology",
        help="Which knowledge base to populate.",
    )
    parser.add_argument(
        "--query",
        action="append",
        default=None,
        help="Override the configured queries (repeatable).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=None,
        help="Max items per query (arXiv papers/abstracts).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.kb == "ophthalmology":
        max_per_query = args.n if args.n is not None else 6
        _scrape_ophthalmology(config, max_per_query, args.query)
    else:
        max_per_query = args.n if args.n is not None else config.data.arxiv_max_papers
        _scrape_papers(config, max_per_query, args.query)


if __name__ == "__main__":
    main()
