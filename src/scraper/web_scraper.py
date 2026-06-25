"""
src/scraper/web_scraper.py
==========================
Harvest a medical / insurance knowledge corpus from trusted public sources.

Why this exists:
    The ophthalmology knowledge base is enriched from two scrape-friendly,
    trusted-source channels so retrieval and fine-tuning see real-world language:

      - Wikipedia (plain-text article extracts via the MediaWiki action API):
        clinical background on retinal disease, anti-VEGF drugs, OCT, and the
        US insurance / prior-authorization landscape.
      - arXiv abstracts (via the `arxiv` client): the ML-meets-ophthalmology /
        insurance research surface (DR detection, OCT segmentation, prior-auth
        NLP, claims ML).

    Everything is written as markdown ".txt" files into data/ophthalmology/ using
    "## Title" section headers, so cli/build_index.py's text-ingestion path picks
    them up exactly like the hand-authored knowledge file. We use plain-text
    extracts (no "[1]" citation markers) so the reference-chunk filter never drops
    legitimate medical prose. Network failures are per-item and non-fatal.
"""

import os
import re
import time

import requests

# Wikipedia requires a descriptive User-Agent; be a good citizen.
_WIKI_API = "https://en.wikipedia.org/w/api.php"
_USER_AGENT = "VisentiaOphthalmologyBot/1.0 (research; contact: ops@visentia.ai)"

# Clinical + drug + imaging articles (ophthalmology domain).
MEDICAL_TOPICS: list[str] = [
    "Macular degeneration",
    "Diabetic retinopathy",
    "Macular edema",
    "Glaucoma",
    "Optical coherence tomography",
    "Retinal vein occlusion",
    "Anti-VEGF",
    "Vascular endothelial growth factor",
    "Aflibercept",
    "Ranibizumab",
    "Faricimab",
    "Bevacizumab",
    "Brolucizumab",
    "Intravitreal administration",
    "Retina",
    "Fundus photography",
]

# US insurance + prior-authorization landscape.
INSURANCE_TOPICS: list[str] = [
    "Prior authorization",
    "Step therapy",
    "Medicare (United States)",
    "Health insurance in the United States",
    "Formulary (pharmacy)",
    "Managed care",
    "Centers for Medicare & Medicaid Services",
    "Health insurance",
]

# Default arXiv queries for the ML-meets-ophthalmology / insurance research surface.
MEDICAL_ARXIV_QUERIES: list[str] = [
    "deep learning diabetic retinopathy detection",
    "optical coherence tomography segmentation deep learning",
    "age-related macular degeneration retinal imaging classification",
    "anti-VEGF treatment response prediction OCT",
    "prior authorization natural language processing healthcare",
    "health insurance claims machine learning",
]


def _slugify(title: str) -> str:
    """Reduce a title to a filesystem-safe, lowercase slug."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_").lower()
    return slug[:60] or "untitled"


def fetch_wikipedia_extract(title: str, max_chars: int = 14000) -> str | None:
    """Return the plain-text extract of a Wikipedia article, or None on failure."""
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "explaintext": "1",
        "redirects": "1",
        "titles": title,
    }
    try:
        resp = requests.get(
            _WIKI_API, params=params, headers={"User-Agent": _USER_AGENT}, timeout=20
        )
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
    except (requests.exceptions.RequestException, ValueError) as error:
        print(f"  [wiki] Failed '{title}': {error}")
        return None

    for page in pages.values():
        extract = (page.get("extract") or "").strip()
        if extract:
            # Collapse the runs of blank lines the API leaves between sections.
            extract = re.sub(r"\n{3,}", "\n\n", extract)
            return extract[:max_chars]
    print(f"  [wiki] No extract for '{title}' (missing page?)")
    return None


def scrape_wikipedia(titles: list[str], out_dir: str, label: str = "wikipedia") -> list[str]:
    """Write each title's plain-text extract as a '## Title' .txt; return file paths."""
    os.makedirs(out_dir, exist_ok=True)
    written: list[str] = []
    for title in titles:
        extract = fetch_wikipedia_extract(title)
        if not extract:
            continue
        path = os.path.join(out_dir, f"wiki_{_slugify(title)}.txt")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(f"## {title}\n\n{extract}\n")
        written.append(path)
        print(f"  [wiki] Saved '{title}' ({len(extract)} chars) -> {os.path.basename(path)}")
        # Be polite to the API between requests.
        time.sleep(0.5)
    print(f"[web_scraper] Wrote {len(written)} Wikipedia articles ({label}).")
    return written


def scrape_arxiv_abstracts(queries: list[str], max_per_query: int, out_dir: str) -> str | None:
    """Collect arXiv title+abstract blocks into one '## ' sectioned .txt.

    Abstracts (not full PDFs) keep this fast and clean. Returns the file path, or
    None if arXiv is unreachable / yields nothing.
    """
    # Imported lazily and guarded: arXiv access may be blocked in some sandboxes,
    # and that must not abort the (Wikipedia-based) corpus build.
    try:
        from src.scraper.arxiv_scraper import search_arxiv
    except ImportError as error:
        print(f"[web_scraper] arxiv unavailable: {error}")
        return None

    os.makedirs(out_dir, exist_ok=True)
    blocks: list[str] = []
    seen: set[str] = set()
    for query in queries:
        try:
            papers = search_arxiv(query, max_per_query)
        except Exception as error:  # noqa: BLE001 — arXiv hiccup is non-fatal
            print(f"  [arxiv] query failed '{query}': {error}")
            continue
        for paper in papers:
            if paper.arxiv_id in seen or not paper.abstract:
                continue
            seen.add(paper.arxiv_id)
            blocks.append(f"## {paper.title}\n\n{paper.abstract}\n")
        time.sleep(1)

    if not blocks:
        print("[web_scraper] No arXiv abstracts collected (network blocked?).")
        return None

    path = os.path.join(out_dir, "arxiv_abstracts.txt")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(blocks))
    print(f"[web_scraper] Wrote {len(blocks)} arXiv abstracts -> {os.path.basename(path)}")
    return path


def scrape_medical_corpus(
    out_dir: str,
    arxiv_queries: list[str] | None = None,
    max_per_query: int = 6,
) -> list[str]:
    """Scrape Wikipedia (medical + insurance) and arXiv abstracts into out_dir."""
    print(f"[web_scraper] Building medical/insurance corpus in {out_dir} ...")
    written: list[str] = []
    written += scrape_wikipedia(MEDICAL_TOPICS, out_dir, label="ophthalmology")
    written += scrape_wikipedia(INSURANCE_TOPICS, out_dir, label="insurance/prior-auth")

    arxiv_path = scrape_arxiv_abstracts(
        arxiv_queries or MEDICAL_ARXIV_QUERIES, max_per_query, out_dir
    )
    if arxiv_path:
        written.append(arxiv_path)

    print(f"[web_scraper] Done. {len(written)} source files written to {out_dir}.")
    return written
