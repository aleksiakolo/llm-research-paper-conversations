"""
conftest.py (repo root)
=======================
Shared pytest configuration and fixtures for the whole test suite.

Why it lives at the repo root: pytest imports the root conftest before collecting
any tests, which lets us (1) pin OpenMP to a single thread BEFORE faiss/torch are
imported anywhere — the multi-thread combination segfaults on macOS — and
(2) guarantee `import src...` resolves regardless of the working directory.
"""

import os

# MUST run before any test imports faiss or torch. faiss-cpu and torch each ship
# their own OpenMP runtime; letting both go multi-threaded segfaults the process.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.indexing.chunker import TextChunk  # noqa: E402  (after sys.path setup)


@pytest.fixture
def sample_chunks():
    """A small, deterministic set of TextChunks usable across indexing/eval tests."""
    return [
        TextChunk(
            "paperA__Introduction__0",
            "paperA",
            "Retrieval augmented generation reduces hallucination by grounding "
            "answers in retrieved source context rather than model memory.",
            "Introduction",
            0,
        ),
        TextChunk(
            "paperA__Methods__0",
            "paperA",
            "We fine-tune the base model with LoRA low-rank adapters, which cut "
            "the number of trainable parameters by orders of magnitude.",
            "Methods",
            0,
        ),
        TextChunk(
            "paperB__Results__0",
            "paperB",
            "BLEU and ROUGE measure n-gram overlap and are common automatic "
            "metrics for evaluating text generation quality.",
            "Results",
            0,
        ),
    ]


@pytest.fixture
def sample_parsed_doc():
    """A ParsedDocument with two named sections, for chunking/indexing tests."""
    from src.scraper.pdf_parser import ParsedDocument

    return ParsedDocument(
        title="A Study of Retrieval Augmented Generation",
        abstract="We study how retrieval augmented generation grounds language models.",
        sections=[
            {"heading": "Introduction", "text": "RAG grounds LLM answers in retrieved text."},
            {"heading": "Methods", "text": "We index chunks with FAISS and an embedding model."},
        ],
        full_text="A Study of Retrieval Augmented Generation. We study how RAG works.",
        source_file="data/papers/test_paper.pdf",
        num_pages=3,
    )
