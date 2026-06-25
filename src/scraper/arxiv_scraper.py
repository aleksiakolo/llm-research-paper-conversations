"""
src/scraper/arxiv_scraper.py
============================
Search arXiv and download paper PDFs for the knowledge base.

Why this exists:
    The pipeline needs a reproducible corpus of research papers to chunk and
    index. This module wraps the `arxiv` client to search by query, then pulls
    the PDFs to disk. It is deliberately polite (sleeps between requests, skips
    files already on disk, dedupes across queries) so re-runs are cheap and we
    stay a good citizen of the arXiv servers.
"""

import os
import re
import time
from dataclasses import dataclass, field

import arxiv
import requests


@dataclass
class ArxivPaper:
    """Metadata for a single arXiv paper plus its PDF link."""

    arxiv_id: str
    title: str
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    pdf_url: str = ""
    published: str = ""
    categories: list[str] = field(default_factory=list)


def search_arxiv(query: str, max_results: int) -> list[ArxivPaper]:
    """Return up to `max_results` ArxivPaper hits for a search query."""
    print(f"Searching arXiv: '{query}' (max {max_results})")

    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    papers = []
    for result in client.results(search):
        # Authors and categories arrive as objects; flatten to plain strings so
        # ArxivPaper stays trivially serializable.
        authors = [author.name for author in result.authors]
        papers.append(
            ArxivPaper(
                arxiv_id=result.get_short_id(),
                title=result.title.strip(),
                authors=authors,
                abstract=result.summary.strip(),
                pdf_url=result.pdf_url,
                published=str(result.published),
                categories=list(result.categories),
            )
        )

    print(f"  Found {len(papers)} papers")
    return papers


def _clean_filename_title(title: str) -> str:
    """Reduce a paper title to a filesystem-safe, length-capped slug."""
    # Keep only characters that are safe and readable in a filename; collapse
    # any run of removed characters into single spaces, then trim length.
    safe = re.sub(r"[^A-Za-z0-9 _-]", " ", title)
    safe = re.sub(r"\s+", " ", safe).strip()
    return safe[:80]


def download_paper(paper: ArxivPaper, output_dir: str) -> str:
    """Download a paper's PDF (skipping if present) and return its file path."""
    clean_title = _clean_filename_title(paper.title)
    filename = f"{paper.arxiv_id}_{clean_title}.pdf"
    file_path = os.path.join(output_dir, filename)

    # Idempotent re-runs: never re-download a PDF we already have on disk.
    if os.path.exists(file_path):
        print(f"  Skip (exists): {filename}")
        return file_path

    print(f"  Downloading: {filename}")
    response = requests.get(paper.pdf_url, timeout=30)
    response.raise_for_status()

    with open(file_path, "wb") as handle:
        handle.write(response.content)

    # Be polite to arXiv between downloads rather than hammering the server.
    time.sleep(1)
    return file_path


def scrape_papers(queries: list[str], max_per_query: int, output_dir: str) -> list[str]:
    """Search every query, dedupe across them, and download all new PDFs."""
    os.makedirs(output_dir, exist_ok=True)

    downloaded_paths = []
    seen_ids = set()  # dedupe across ALL queries, not just within one

    for query in queries:
        papers = search_arxiv(query, max_per_query)

        for paper in papers:
            # A paper can surface under several queries; download it once.
            if paper.arxiv_id in seen_ids:
                continue
            seen_ids.add(paper.arxiv_id)

            try:
                path = download_paper(paper, output_dir)
                downloaded_paths.append(path)
            except Exception as error:  # noqa: BLE001 - skip a failed download
                print(f"  Failed: {paper.arxiv_id}: {error}")

        # Pause between searches to avoid bursty traffic to the API.
        time.sleep(2)

    print(f"Done. {len(downloaded_paths)} PDFs in {output_dir}")
    return downloaded_paths
