"""Search arXiv and download paper PDFs for the knowledge base."""

import os
import re
import time
from dataclasses import dataclass, field

import arxiv
import requests


@dataclass
class ArxivPaper:
    arxiv_id: str
    title: str
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    pdf_url: str = ""
    published: str = ""
    categories: list[str] = field(default_factory=list)


def search_arxiv(query: str, max_results: int) -> list[ArxivPaper]:
    print(f"Searching arXiv: '{query}' (max {max_results})")

    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    papers = []
    for result in client.results(search):
        authors = [author.name for author in result.authors]
        papers.append(
            ArxivPaper(
                arxiv_id=result.get_short_id(),
                title=result.title.strip(),
                authors=authors,
                abstract=result.summary.strip(),
                pdf_url=result.pdf_url or "",
                published=str(result.published),
                categories=list(result.categories),
            )
        )

    print(f"  Found {len(papers)} papers")
    return papers


def _clean_filename_title(title: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9 _-]", " ", title)
    safe = re.sub(r"\s+", " ", safe).strip()
    return safe[:80]


def download_paper(paper: ArxivPaper, output_dir: str) -> str:
    clean_title = _clean_filename_title(paper.title)
    filename = f"{paper.arxiv_id}_{clean_title}.pdf"
    file_path = os.path.join(output_dir, filename)

    if os.path.exists(file_path):
        print(f"  Skip (exists): {filename}")
        return file_path

    print(f"  Downloading: {filename}")
    response = requests.get(paper.pdf_url, timeout=30)
    response.raise_for_status()

    with open(file_path, "wb") as handle:
        handle.write(response.content)

    time.sleep(1)  # be polite to arXiv between downloads
    return file_path


def scrape_papers(queries: list[str], max_per_query: int, output_dir: str) -> list[str]:
    os.makedirs(output_dir, exist_ok=True)

    downloaded_paths = []
    seen_ids = set()  # dedupe across all queries, not just within one

    for query in queries:
        papers = search_arxiv(query, max_per_query)

        for paper in papers:
            if paper.arxiv_id in seen_ids:
                continue
            seen_ids.add(paper.arxiv_id)

            try:
                path = download_paper(paper, output_dir)
                downloaded_paths.append(path)
            except Exception as error:  # noqa: BLE001 - skip a failed download
                print(f"  Failed: {paper.arxiv_id}: {error}")

        time.sleep(2)

    print(f"Done. {len(downloaded_paths)} PDFs in {output_dir}")
    return downloaded_paths
