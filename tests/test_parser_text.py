"""
tests/test_parser_text.py
=========================
Unit tests for the PDF text-cleaning helpers (src/scraper/text_cleaner.py) and
the pure-Python parsing logic in src/scraper/pdf_parser.py.

These tests never touch a real PDF, network, or model: they exercise the regex
and string logic directly on synthetic inputs.
"""

from src.scraper.pdf_parser import (
    ParsedDocument,
    extract_abstract,
    extract_sections,
    parse_directory,
)
from src.scraper.text_cleaner import clean_text, is_mostly_printable


# --------------------------------------------------------------------------- #
# clean_text
# --------------------------------------------------------------------------- #
def test_clean_text_dehyphenates_across_newline():
    assert clean_text("foo-\nbar") == "foobar"


def test_clean_text_collapses_multiple_spaces():
    assert clean_text("a    b") == "a b"
    assert clean_text("one  two   three") == "one two three"


def test_clean_text_collapses_three_or_more_newlines():
    # 3+ newlines collapse to exactly two; a double newline is left untouched.
    assert clean_text("x\n\n\n\n\ny") == "x\n\ny"
    assert clean_text("x\n\ny") == "x\n\ny"


def test_clean_text_masks_email():
    assert clean_text("contact me at john@example.com please") == ("contact me at [email] please")


def test_clean_text_masks_http_and_https_urls():
    assert clean_text("see https://example.com/path here") == "see [url] here"
    assert clean_text("see http://example.com here") == "see [url] here"


def test_clean_text_strips_simple_latex_command():
    # \cite{smith2020} is removed entirely, leaving the surrounding text.
    assert clean_text(r"before \cite{smith2020} after").strip() == "before  after".strip()
    assert "cite" not in clean_text(r"x \cite{a} y")


# --------------------------------------------------------------------------- #
# is_mostly_printable
# --------------------------------------------------------------------------- #
def test_is_mostly_printable_true_for_plain_ascii():
    assert is_mostly_printable("hello world plain ascii") is True


def test_is_mostly_printable_false_for_non_printable_dominated():
    # A string that is overwhelmingly control characters falls below threshold.
    assert is_mostly_printable("\x00\x01\x02\x03\x04\x05\x06\x07 a") is False


def test_is_mostly_printable_empty_is_true():
    assert is_mostly_printable("") is True


# --------------------------------------------------------------------------- #
# extract_abstract
# --------------------------------------------------------------------------- #
def test_extract_abstract_pattern_one_line_then_text():
    text = (
        "Some Title\n"
        "Abstract\n"
        "This paper presents a method for retrieval.\n\n"
        "Introduction body follows here."
    )
    assert extract_abstract(text) == "This paper presents a method for retrieval."


def test_extract_abstract_pattern_two_inline_em_dash():
    body = "We describe an inline IEEE style abstract that runs long enough. " + ("x" * 100)
    text = "Abstract—" + body + "\n\nrest of paper"
    result = extract_abstract(text)
    assert result == body


def test_extract_abstract_returns_empty_when_absent():
    assert extract_abstract("No abstract marker anywhere in this body text.") == ""


# --------------------------------------------------------------------------- #
# extract_sections
# --------------------------------------------------------------------------- #
def _intro_methods_front():
    """Front matter with two numbered sections, long enough to anchor the cut."""
    return (
        "\n1. Introduction\n"
        "This is the introduction body about retrieval augmented generation. "
        "It explains the motivation and contribution of the work in detail here.\n"
        "\n2. Methods\n"
        "We describe the methodology and approach used for the experiments here. "
        "We rely on FAISS indexing and an embedding model for the retrieval step.\n"
    )


def test_extract_sections_splits_numbered_headings():
    secs = extract_sections(_intro_methods_front())
    headings = [s["heading"] for s in secs]
    assert headings == ["1. Introduction", "2. Methods"]
    assert "introduction body" in secs[0]["text"]
    assert "methodology and approach" in secs[1]["text"]


def test_extract_sections_splits_named_headings():
    text = (
        "\nIntroduction\n"
        "This introduction explains the background and motivation thoroughly here.\n"
        "\nMethods\n"
        "These methods describe the experimental setup and procedure in full detail.\n"
    )
    secs = extract_sections(text)
    assert [s["heading"] for s in secs] == ["Introduction", "Methods"]


def test_extract_sections_drops_trailing_bibliography():
    # Build a synthetic doc whose back half is a "[1] Firstname Lastname,"
    # reference list; assert those entries are stripped before splitting.
    back = (
        "\n[1] Firstname Lastname, A great paper about things, Journal of Stuff, 2020.\n"
        "[2] Other Person, Another paper title here, Conference Proceedings, 2021.\n"
        "[3] Third Author, Yet another reference entry, Some Venue, 2022.\n"
    )
    text = _intro_methods_front() + back

    secs = extract_sections(text)
    joined = " ".join(s["text"] for s in secs)

    # Real sections survive...
    assert "1. Introduction" in [s["heading"] for s in secs]
    assert "2. Methods" in [s["heading"] for s in secs]
    # ...but every bibliography entry is gone.
    assert "Firstname Lastname" not in joined
    assert "Other Person" not in joined
    assert "Third Author" not in joined


def test_extract_sections_no_headings_returns_single_block():
    text = "Just a wall of prose with no recognizable section headings present."
    secs = extract_sections(text)
    assert len(secs) == 1
    assert secs[0]["heading"] == ""
    assert secs[0]["text"] == text


# --------------------------------------------------------------------------- #
# ParsedDocument.to_chunks_text
# --------------------------------------------------------------------------- #
def test_to_chunks_text_joins_title_abstract_and_sections():
    doc = ParsedDocument(
        title="The Title",
        abstract="The abstract.",
        sections=[
            {"heading": "Intro", "text": "section one body"},
            {"heading": "Methods", "text": "section two body"},
        ],
        full_text="ignored full text",
        source_file="x.pdf",
        num_pages=2,
    )
    expected = "The Title\n\nThe abstract.\n\nsection one body\n\nsection two body"
    assert doc.to_chunks_text() == expected


def test_to_chunks_text_drops_empty_parts(sample_parsed_doc):
    # Empty abstract / section text are skipped rather than producing blank joins.
    doc = ParsedDocument(
        title="Only Title",
        abstract="",
        sections=[{"heading": "X", "text": ""}],
        full_text="f",
        source_file="x.pdf",
        num_pages=1,
    )
    assert doc.to_chunks_text() == "Only Title"

    # The shared fixture has a title, abstract, and two non-empty sections.
    chunks = sample_parsed_doc.to_chunks_text()
    assert sample_parsed_doc.title in chunks
    assert sample_parsed_doc.abstract in chunks
    assert "RAG grounds LLM answers" in chunks
    assert "We index chunks with FAISS" in chunks


# --------------------------------------------------------------------------- #
# parse_directory
# --------------------------------------------------------------------------- #
def test_parse_directory_missing_dir_returns_empty_list():
    assert parse_directory("definitely/missing/dir") == []
