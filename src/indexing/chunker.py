"""
src/indexing/chunker.py
=======================
Turn cleaned document text into overlapping, sentence-aware chunks.

Why this exists:
    Retrieval quality lives and dies on chunk boundaries. Splitting blindly on a
    fixed character count slices sentences (and abbreviations like "et al.") in
    half, which produces embeddings for fragments that mean nothing. So we split
    on sentence boundaries first, then pack whole sentences into chunks up to a
    size budget, carrying a little overlap forward so context survives across
    boundaries.

    TextChunk is the shared currency of the whole indexing/retrieval layer: the
    FAISS store, the retriever, and the notebooks all pass these objects around.
    Its `chunk_id` format and `to_dict`/`from_dict` shape are a contract other
    modules rely on, so they are kept deliberately rigid.
"""

import json
import os
import re
from dataclasses import dataclass


@dataclass
class TextChunk:
    """One retrievable unit of text plus the metadata needed to cite it."""

    chunk_id: str
    source: str
    text: str
    section: str
    chunk_index: int

    def to_dict(self) -> dict:
        """Return a plain dict of all five fields for JSON serialization."""
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "text": self.text,
            "section": self.section,
            "chunk_index": self.chunk_index,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TextChunk":
        """Rebuild a TextChunk from a dict produced by to_dict()."""
        return cls(
            chunk_id=d["chunk_id"],
            source=d["source"],
            text=d["text"],
            section=d["section"],
            chunk_index=d["chunk_index"],
        )


# Abbreviations that legitimately end with a period mid-sentence. We must NOT
# treat the period after any of these as a sentence boundary, or "et al. 2020"
# becomes two chunks. Order matters only for readability here.
_ABBREVIATIONS = [
    "et",
    "al",
    "vs",
    "Dr",
    "Mr",
    "Mrs",
    "Prof",
    "Fig",
    "Eq",
    "Sec",
    "cf",
    "e\\.g",
    "i\\.e",
]

# Build the split pattern once at import time. We split when:
#   - a sentence-ending mark (. ? !) is followed by whitespace and an uppercase
#     letter, AND
#   - the text immediately before the mark is NOT one of our abbreviations.
# The negative lookbehind guards the abbreviation case; the lookahead requires
# the next sentence to actually start with a capital so decimals like "3.14"
# and lowercase continuations don't trigger a split.
_LOOKBEHIND = "(?<!" + ")(?<!".join(_ABBREVIATIONS) + ")"
_SENTENCE_SPLIT = re.compile(_LOOKBEHIND + r"(?<=[.?!])\s+(?=[A-Z])")


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences, keeping abbreviations like "et al." intact."""
    if not text:
        return []

    parts = _SENTENCE_SPLIT.split(text)

    # Drop blanks and trim surrounding whitespace. A flat loop (not a nested
    # comprehension) keeps this readable and easy to step through.
    sentences = []
    for part in parts:
        cleaned = part.strip()
        if cleaned:
            sentences.append(cleaned)
    return sentences


def chunk_document(
    doc_text: str,
    source: str,
    section: str,
    chunk_size: int,
    chunk_overlap: int,
    min_size: int,
) -> list[TextChunk]:
    """Pack sentences into overlapping character-budgeted chunks for one section."""
    sentences = split_into_sentences(doc_text)
    chunks: list[TextChunk] = []
    current = ""
    chunk_index = 0

    for sentence in sentences:
        # Would appending this sentence push us past the budget? If the current
        # chunk already holds something, flush it before starting fresh. We test
        # before appending so an oversized chunk is emitted, not silently grown.
        candidate = (current + " " + sentence).strip() if current else sentence
        if current and len(candidate) > chunk_size:
            chunk_index = _emit_chunk(chunks, current, source, section, chunk_index, min_size)
            # Seed the next chunk with the tail of the one we just emitted so a
            # reader (and the embedder) keeps context across the boundary.
            overlap_seed = current[-chunk_overlap:] if chunk_overlap else ""
            current = (overlap_seed + " " + sentence).strip()
        else:
            current = candidate

    # Flush whatever is left in the buffer once the sentences run out.
    if current:
        _emit_chunk(chunks, current, source, section, chunk_index, min_size)

    return chunks


def _emit_chunk(
    chunks: list[TextChunk],
    text: str,
    source: str,
    section: str,
    chunk_index: int,
    min_size: int,
) -> int:
    """Append a TextChunk if it clears min_size; return the next chunk_index."""
    text = text.strip()
    # Tiny chunks (e.g. a lone overlap fragment) add noise to retrieval, so we
    # drop them and do NOT consume an index — keeping chunk_index gap-free.
    if len(text) < min_size:
        return chunk_index

    chunk_id = f"{source}__{section}__{chunk_index}"
    chunks.append(TextChunk(chunk_id, source, text, section, chunk_index))
    return chunk_index + 1


def save_chunks(chunks: list[TextChunk], output_path: str) -> None:
    """Write chunks to a JSON file as a list of dicts."""
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    payload = [chunk.to_dict() for chunk in chunks]
    with open(output_path, "w") as handle:
        json.dump(payload, handle, indent=2)

    print(f"[chunker] Saved {len(chunks)} chunks -> {output_path}")


def load_chunks(path: str) -> list[TextChunk]:
    """Read a JSON file of chunk dicts back into TextChunk objects."""
    if not os.path.exists(path):
        print(f"[chunker] No chunk file at '{path}'.")
        print("[chunker] Fix: run the chunking step first (cli/build_index.py).")
        return []

    with open(path) as handle:
        payload = json.load(handle)

    chunks = []
    for record in payload:
        chunks.append(TextChunk.from_dict(record))

    print(f"[chunker] Loaded {len(chunks)} chunks from {path}")
    return chunks
