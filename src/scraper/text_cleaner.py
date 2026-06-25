"""
src/scraper/text_cleaner.py
===========================
Reusable text-cleaning helpers for raw PDF text.

Why this exists:
    Research-paper PDFs extract into messy text: words hyphenated across line
    breaks, stray page numbers, inline emails/URLs, leftover LaTeX commands, and
    garbled equation glyphs. The parser (pdf_parser.py) leans on these helpers
    so the cleaning logic lives in exactly one place and can be unit-tested on
    its own without needing a real PDF.
"""

import re


def clean_text(text: str) -> str:
    """Return a normalized, de-noised version of raw extracted PDF text."""
    # De-hyphenate words split across a line break ("inter-\nnal" -> "internal")
    # BEFORE collapsing whitespace, otherwise the newline anchor disappears.
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r" +", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Page-number-only lines add no semantic value and pollute chunks.
    text = re.sub(r"^\d+\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\S+@\S+\.\S+", "[email]", text)
    text = re.sub(r"http[s]?://\S+", "[url]", text)
    # Strip simple LaTeX commands that survived PDF extraction (e.g. \cite{...}).
    text = re.sub(r"\\[a-zA-Z]+\{[^}]*\}", "", text)
    return text


def is_mostly_printable(line: str, threshold: float = 0.8) -> bool:
    """Report whether a line is predominantly normal printable characters."""
    # Empty lines have nothing garbled, so treat them as printable and let the
    # caller decide what to do with blank content.
    if not line:
        return True

    printable_count = 0
    for char in line:
        if char.isprintable():
            printable_count += 1

    # A low printable ratio usually means an equation or figure glyph dump,
    # which we want to drop rather than feed downstream.
    return (printable_count / len(line)) >= threshold


def clean_blocks_text(text: str) -> str:
    """Drop garbled and trivially short lines, then normalize the remainder."""
    kept_lines = []
    for line in text.split("\n"):
        stripped = line.strip()

        # Skip equation/figure noise that is mostly non-printable characters.
        if not is_mostly_printable(line):
            continue

        # Very short blocks are typically page furniture (headers, captions
        # fragments, lone numbers) rather than real prose.
        if len(stripped) < 20:
            continue

        kept_lines.append(line)

    return clean_text("\n".join(kept_lines))
