"""Parse research-paper PDFs into structured ParsedDocument objects."""

import glob
import os
import re
from dataclasses import dataclass

import fitz  # PyMuPDF

from src.scraper.text_cleaner import clean_text, is_mostly_printable

_DROP_HEADINGS = {
    "references",
    "bibliography",
    "works cited",
    "acknowledgments",
    "acknowledgements",
    "citations",
}

_REFERENCES_RE = re.compile(
    r"\n\s*(?:\d+\.?\s*)?(?:references|bibliography|works cited)\s*\n",
    re.IGNORECASE,
)

# Fallback for PDFs that lose the "References" header: the numbered list still
# tends to start with "[1] Firstname Lastname".
_NUMBERED_BIB_RE = re.compile(r"\n\s*\[1\]\s+[A-Z][A-Za-z.'-]+\s+[A-Z]")


def _strip_references(text: str) -> str:
    candidates = []

    header_matches = list(_REFERENCES_RE.finditer(text))
    if header_matches:
        candidates.append(header_matches[-1].start())

    numbered = _NUMBERED_BIB_RE.search(text)
    if numbered:
        candidates.append(numbered.start())

    # Only trust a cut in the back ~70% of the document; an earlier hit is almost
    # always an in-text citation rather than the start of the reference list.
    candidates = [c for c in candidates if c >= len(text) * 0.3]
    if not candidates:
        return text

    return text[: min(candidates)]


@dataclass
class ParsedDocument:
    title: str
    abstract: str
    sections: list[dict]  # each: {"heading": str, "text": str}
    full_text: str
    source_file: str
    num_pages: int

    def to_chunks_text(self) -> str:
        parts = [self.title, self.abstract]
        for section in self.sections:
            parts.append(section.get("text", ""))
        return "\n\n".join(part for part in parts if part)


def extract_abstract(text: str) -> str:
    # Common "Abstract\n<body>" block layout.
    pattern_one = re.compile(
        r"(?:^|\n)abstract\s*\n(.*?)(?:\n\n|\n(?:1\.|introduction|keywords))",
        re.IGNORECASE | re.DOTALL,
    )
    match = pattern_one.search(text)
    if match:
        return match.group(1).strip()[:2000]

    # Inline "Abstract— ..." / "Abstract: ..." variant in IEEE-style papers.
    pattern_two = re.compile(
        r"Abstract[—–\-:]\s*(.{100,1000}?)(?:\n\n|\nKeywords|\n1\.)",
        re.DOTALL,
    )
    match = pattern_two.search(text)
    if match:
        return match.group(1).strip()[:2000]

    return ""


def extract_sections(text: str) -> list[dict]:
    text = _strip_references(text)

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

        body_start = match.end()
        body_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()

        if heading.lower().strip() in _DROP_HEADINGS:
            continue

        sections.append({"heading": heading, "text": body})

    # Everything matched may have been dropped; never return an empty list.
    if not sections:
        return [{"heading": "", "text": text}]
    return sections


def _collect_text_blocks(document) -> list:
    collected = []
    for page_num, page in enumerate(document):
        for block in page.get_text("blocks"):
            # blocks tuple: (x0, y0, x1, y1, text, block_no, block_type);
            # block_type 0 carries text, 1 is an image.
            x0, y0 = block[0], block[1]
            block_text, block_type = block[4], block[6]
            if block_type != 0:
                continue
            collected.append((page_num, x0, y0, block_text))
    return collected


def _blocks_to_full_text(blocks: list) -> str:
    # Sort by page, then a coarse vertical band (y0 in 30px buckets), then x0 so
    # two-column layouts read top-to-bottom within each column.
    ordered = sorted(blocks, key=lambda b: (b[0], round(b[2] / 30), b[1]))

    kept = []
    for _page_num, _x0, _y0, block_text in ordered:
        stripped = block_text.strip()
        if len(stripped) < 20:
            continue
        if not is_mostly_printable(stripped):
            continue
        kept.append(block_text)

    return clean_text("\n".join(kept))


def _extract_title(document) -> str:
    if document.page_count == 0:
        return ""

    first_page = document[0]
    blocks = first_page.get_text("blocks")

    for block in blocks[:5]:
        if block[6] != 0:
            continue
        candidate = block[4].strip()
        # 20-300 chars filters out lone author lines and runaway paragraphs.
        if 20 <= len(candidate) <= 300:
            return candidate.replace("\n", " ").strip()

    return ""


def parse_pdf(pdf_path: str) -> ParsedDocument | None:
    filename = os.path.basename(pdf_path)
    print(f"Parsing: {filename}")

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
