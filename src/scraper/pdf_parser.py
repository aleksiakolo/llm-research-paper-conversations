"""
src/scraper/pdf_parser.py
=========================
Turn messy research-paper PDFs into clean, structured `ParsedDocument` objects.

Why this exists:
    Downstream stages (chunking, indexing, fine-tuning) need clean prose split
    into title / abstract / sections, not a wall of raw PDF text. Research PDFs
    are especially hostile: two-column layouts that interleave badly when read
    naively, hyphenated words, equation glyph dumps, and reference lists that
    add noise without adding answerable content. This module handles those
    quirks so the rest of the pipeline can assume tidy input.

Design choice: we read PyMuPDF "blocks" (positioned text rectangles) and sort
them by horizontal band then x-position. That single sort key is what makes a
two-column paper read top-to-bottom within each column instead of zig-zagging
across both columns line by line.
"""

import glob
import os
import re
from dataclasses import dataclass

import fitz  # PyMuPDF

from src.scraper.text_cleaner import clean_text, is_mostly_printable

# Headings we drop entirely: their content (citations, thanks) is not something
# users ask questions about and it dilutes retrieval quality.
_DROP_HEADINGS = {
    "references",
    "bibliography",
    "works cited",
    "acknowledgments",
    "acknowledgements",
    "citations",
}

# A standalone "References"/"Bibliography" line (optionally numbered) marks the
# start of the bibliography. It is NOT in the section-split pattern, so without
# this the whole reference list gets absorbed into the last real section and
# pollutes retrieval with citation fragments.
_REFERENCES_RE = re.compile(
    r"\n\s*(?:\d+\.?\s*)?(?:references|bibliography|works cited)\s*\n",
    re.IGNORECASE,
)

# Many PDFs lose the literal "References" header during block reconstruction, but
# the numbered list still starts with "[1] Firstname Lastname". That pattern is a
# reliable second signal for where the bibliography begins.
_NUMBERED_BIB_RE = re.compile(r"\n\s*\[1\]\s+[A-Z][A-Za-z.'-]+\s+[A-Z]")


def _strip_references(text: str) -> str:
    """Cut the bibliography off the document so citation lists never get chunked."""
    candidates = []

    header_matches = list(_REFERENCES_RE.finditer(text))
    if header_matches:
        candidates.append(header_matches[-1].start())

    numbered = _NUMBERED_BIB_RE.search(text)
    if numbered:
        candidates.append(numbered.start())

    # Only trust a cut in the back ~70% of the document; an earlier hit is almost
    # always an in-text citation, not the start of the reference list.
    candidates = [c for c in candidates if c >= len(text) * 0.3]
    if not candidates:
        return text

    # Cut at the earliest trustworthy marker so nothing after it leaks in.
    return text[: min(candidates)]


@dataclass
class ParsedDocument:
    """A single parsed paper, normalized into title/abstract/sections."""

    title: str
    abstract: str
    sections: list[dict]  # each: {"heading": str, "text": str}
    full_text: str
    source_file: str
    num_pages: int

    def to_chunks_text(self) -> str:
        """Return one string joining title, abstract, and all section bodies."""
        # Section bodies carry the bulk of the signal; title and abstract give
        # the chunker useful high-level context to anchor on.
        parts = [self.title, self.abstract]
        for section in self.sections:
            parts.append(section.get("text", ""))
        return "\n\n".join(part for part in parts if part)


def extract_abstract(text: str) -> str:
    """Return the paper's abstract, or an empty string if none is found."""
    # Pattern 1 handles the common "Abstract\n<body>" block layout.
    pattern_one = re.compile(
        r"(?:^|\n)abstract\s*\n(.*?)(?:\n\n|\n(?:1\.|introduction|keywords))",
        re.IGNORECASE | re.DOTALL,
    )
    match = pattern_one.search(text)
    if match:
        return match.group(1).strip()[:2000]

    # Pattern 2 handles the inline "Abstract— ..." / "Abstract: ..." variant
    # seen in IEEE-style two-column papers.
    pattern_two = re.compile(
        r"Abstract[—–\-:]\s*(.{100,1000}?)(?:\n\n|\nKeywords|\n1\.)",
        re.DOTALL,
    )
    match = pattern_two.search(text)
    if match:
        return match.group(1).strip()[:2000]

    return ""


def extract_sections(text: str) -> list[dict]:
    """Split body text into {heading, text} blocks, dropping reference lists."""
    # Remove the bibliography up front so its citation lines never become chunks.
    text = _strip_references(text)

    # Match either a numbered heading ("3.1 Methods") or a well-known named
    # section. finditer lets us slice the body that sits between two headings.
    heading_pattern = re.compile(
        r"\n(\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,60}|"
        r"\b(?:Introduction|Related Work|Background|Methods?|Methodology|"
        r"Approach|Experiments?|Results?|Evaluation|Discussion|Conclusion|"
        r"Limitations?|Acknowledgments?)\b)",
        re.MULTILINE,
    )

    matches = list(heading_pattern.finditer(text))
    if not matches:
        return [{"heading": "", "text": text}]

    sections = []
    for index, match in enumerate(matches):
        heading = match.group(1).strip()

        # Body runs from the end of this heading to the start of the next one
        # (or to end-of-text for the final section).
        body_start = match.end()
        body_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()

        # Drop reference/acknowledgment-style sections; they add noise only.
        if heading.lower().strip() in _DROP_HEADINGS:
            continue

        sections.append({"heading": heading, "text": body})

    # Everything we matched could have been a dropped heading; fall back so the
    # caller never receives an empty section list silently.
    if not sections:
        return [{"heading": "", "text": text}]
    return sections


def _collect_text_blocks(document) -> list:
    """Gather (page_num, x0, y0, text) tuples for every text block in the PDF."""
    collected = []
    for page_num, page in enumerate(document):
        for block in page.get_text("blocks"):
            # blocks tuple: (x0, y0, x1, y1, text, block_no, block_type).
            # block_type 1 is an image; only block_type 0 carries text.
            x0, y0 = block[0], block[1]
            block_text, block_type = block[4], block[6]
            if block_type != 0:
                continue
            collected.append((page_num, x0, y0, block_text))
    return collected


def _blocks_to_full_text(blocks: list) -> str:
    """Order positioned blocks into reading order and return cleaned text."""
    # Sort by page, then by a coarse vertical band (round y0 to 30px buckets),
    # then by x0. Banding-then-x is what reads two columns correctly: blocks in
    # the same horizontal band order left-to-right, columns stack naturally.
    ordered = sorted(blocks, key=lambda b: (b[0], round(b[2] / 30), b[1]))

    kept = []
    for _page_num, _x0, _y0, block_text in ordered:
        stripped = block_text.strip()
        # Skip tiny fragments (page furniture) and mostly-garbled glyph dumps.
        if len(stripped) < 20:
            continue
        if not is_mostly_printable(stripped):
            continue
        kept.append(block_text)

    return clean_text("\n".join(kept))


def _extract_title(document) -> str:
    """Return a best-guess title from the first text blocks on page one."""
    if document.page_count == 0:
        return ""

    first_page = document[0]
    blocks = first_page.get_text("blocks")

    # Inspect only the first few blocks; the title is near the top of page one.
    for block in blocks[:5]:
        if block[6] != 0:
            continue
        candidate = block[4].strip()
        # 20-300 chars filters out lone author lines and runaway paragraphs.
        if 20 <= len(candidate) <= 300:
            return candidate.replace("\n", " ").strip()

    return ""


def parse_pdf(pdf_path: str) -> ParsedDocument | None:
    """Parse one PDF into a ParsedDocument, or return None if it cannot open."""
    filename = os.path.basename(pdf_path)
    print(f"Parsing: {filename}")

    # PyMuPDF raises on corrupt/encrypted files; we degrade gracefully so one
    # bad PDF never aborts a whole directory run.
    try:
        document = fitz.open(pdf_path)
    except Exception as error:  # noqa: BLE001 - report and skip any open failure
        print(f"Failed: {filename}: {error}")
        return None

    try:
        num_pages = document.page_count
        blocks = _collect_text_blocks(document)
        full_text = _blocks_to_full_text(blocks)
        title = _extract_title(document)
    finally:
        document.close()

    abstract = extract_abstract(full_text)
    sections = extract_sections(full_text)

    return ParsedDocument(
        title=title,
        abstract=abstract,
        sections=sections,
        full_text=full_text,
        source_file=pdf_path,
        num_pages=num_pages,
    )


def parse_directory(directory: str) -> list[ParsedDocument]:
    """Parse every PDF in a directory, skipping any that fail to open."""
    # Missing or empty input is the most common first-run mistake, so we point
    # the user straight at the fix instead of returning a bare empty list.
    if not os.path.isdir(directory):
        print(f"No PDFs in {directory}. Run: python cli/scrape.py")
        return []

    pdf_paths = sorted(glob.glob(os.path.join(directory, "*.pdf")))
    if not pdf_paths:
        print(f"No PDFs in {directory}. Run: python cli/scrape.py")
        return []

    documents = []
    for pdf_path in pdf_paths:
        parsed = parse_pdf(pdf_path)
        if parsed is not None:
            documents.append(parsed)

    print(f"Parsed {len(documents)} of {len(pdf_paths)} PDFs in {directory}")
    return documents
