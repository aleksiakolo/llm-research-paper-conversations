"""Download arXiv research PDFs into data/papers/.

python cli/scrape.py
python cli/scrape.py --n 5
python cli/scrape.py --query "retrieval augmented generation"
"""

import argparse
import sys

sys.path.insert(0, ".")

from src.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape arXiv PDFs into data/papers/.")
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument(
        "--query",
        action="append",
        default=None,
        help="Override the configured queries (repeatable).",
    )
    parser.add_argument("--n", type=int, default=None, help="Max papers per query.")
    args = parser.parse_args()

    config = load_config(args.config)
    from src.scraper.arxiv_scraper import scrape_papers

    queries = args.query or config.data.arxiv_queries
    max_per_query = args.n if args.n is not None else config.data.arxiv_max_papers
    output_dir = config.data.papers_dir

    print(f"Scraping {len(queries)} queries, up to {max_per_query} papers each -> {output_dir}")
    paths = scrape_papers(queries, max_per_query, output_dir)
    print(f"\n{output_dir} gained {len(paths)} new files this run.")
    print("Next: OMP_NUM_THREADS=1 python cli/build_index.py --rebuild")


if __name__ == "__main__":
    main()
