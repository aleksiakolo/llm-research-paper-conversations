"""Turn cleaned document text into overlapping, sentence-aware chunks."""

import json
import os
import re
from dataclasses import dataclass


@dataclass
class TextChunk:
    chunk_id: str
    source: str
    text: str
    section: str
    chunk_index: int

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "text": self.text,
            "section": self.section,
            "chunk_index": self.chunk_index,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TextChunk":
        return cls(
            chunk_id=d["chunk_id"],
            source=d["source"],
            text=d["text"],
            section=d["section"],
            chunk_index=d["chunk_index"],
        )


# Abbreviations whose trailing period must not be read as a sentence boundary.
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

# Split on .?! + whitespace + capital, but not after an abbreviation. The
# capital lookahead keeps decimals like "3.14" from triggering a split.
_LOOKBEHIND = "(?<!" + ")(?<!".join(_ABBREVIATIONS) + ")"
_SENTENCE_SPLIT = re.compile(_LOOKBEHIND + r"(?<=[.?!])\s+(?=[A-Z])")


def split_into_sentences(text: str) -> list[str]:
    if not text:
        return []

    parts = _SENTENCE_SPLIT.split(text)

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
    sentences = split_into_sentences(doc_text)
    chunks: list[TextChunk] = []
    current = ""
    chunk_index = 0

    for sentence in sentences:
        # Flush before appending so an oversized sentence becomes its own chunk
        # rather than silently growing the current one past the budget.
        candidate = (current + " " + sentence).strip() if current else sentence
        if current and len(candidate) > chunk_size:
            chunk_index = _emit_chunk(chunks, current, source, section, chunk_index, min_size)
            overlap_seed = current[-chunk_overlap:] if chunk_overlap else ""
            current = (overlap_seed + " " + sentence).strip()
        else:
            current = candidate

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
    text = text.strip()
    # Drop tiny chunks without consuming an index, keeping chunk_index gap-free.
    if len(text) < min_size:
        return chunk_index

    chunk_id = f"{source}__{section}__{chunk_index}"
    chunks.append(TextChunk(chunk_id, source, text, section, chunk_index))
    return chunk_index + 1


def save_chunks(chunks: list[TextChunk], output_path: str) -> None:
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    payload = [chunk.to_dict() for chunk in chunks]
    with open(output_path, "w") as handle:
        json.dump(payload, handle, indent=2)

    print(f"[chunker] Saved {len(chunks)} chunks -> {output_path}")


def load_chunks(path: str) -> list[TextChunk]:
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
