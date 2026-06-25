"""Tests for src/indexing/chunker.py.

Covers the TextChunk serialization contract, sentence splitting that respects
abbreviations, the chunk_document budgeting/overlap/min_size behavior, and the
save_chunks/load_chunks file roundtrip.
"""

from src.indexing.chunker import (
    TextChunk,
    chunk_document,
    load_chunks,
    save_chunks,
    split_into_sentences,
)


def test_to_dict_shape_and_values():
    chunk = TextChunk("paperA__Introduction__0", "paperA", "hello world", "Introduction", 0)
    assert chunk.to_dict() == {
        "chunk_id": "paperA__Introduction__0",
        "source": "paperA",
        "text": "hello world",
        "section": "Introduction",
        "chunk_index": 0,
    }


def test_to_dict_from_dict_roundtrip(sample_chunks):
    for chunk in sample_chunks:
        restored = TextChunk.from_dict(chunk.to_dict())
        assert restored == chunk
        assert isinstance(restored, TextChunk)


def test_chunk_id_format():
    # chunk_id is a documented contract: f"{source}__{section}__{index}".
    chunks = chunk_document(
        "This sentence is long enough to survive the minimum size filter here.",
        source="myDoc",
        section="Methods",
        chunk_size=500,
        chunk_overlap=0,
        min_size=5,
    )
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == f"{chunk.source}__{chunk.section}__{chunk.chunk_index}"
    assert chunk.chunk_id == "myDoc__Methods__0"


def test_split_empty_returns_empty_list():
    assert split_into_sentences("") == []


def test_split_basic_sentence_boundaries():
    text = "The model converged quickly. Results improved on every benchmark."
    sentences = split_into_sentences(text)
    assert sentences == [
        "The model converged quickly.",
        "Results improved on every benchmark.",
    ]


def test_split_keeps_et_al_intact():
    # "et al." followed by lowercase/number must NOT become a sentence boundary,
    # while the genuine boundary before "We" still splits.
    text = "We cite Smith et al. 2020 throughout this work. We agree with them."
    sentences = split_into_sentences(text)
    assert len(sentences) == 2
    assert sentences[0] == "We cite Smith et al. 2020 throughout this work."
    assert sentences[1] == "We agree with them."


def test_split_keeps_fig_abbreviation_intact():
    text = "See Fig. 2 for the trend. The improvement is clear across runs."
    sentences = split_into_sentences(text)
    assert len(sentences) == 2
    assert "Fig. 2" in sentences[0]
    assert sentences[1] == "The improvement is clear across runs."


def test_split_does_not_break_on_decimals():
    text = "The final score is 3.14 overall. It rose sharply after tuning."
    sentences = split_into_sentences(text)
    assert len(sentences) == 2
    assert "3.14" in sentences[0]


def _sentences(count):
    """Build `count` distinct ~25-char sentences for budgeting tests."""
    words = [
        "alpha",
        "bravo",
        "charlie",
        "delta",
        "echo",
        "foxtrot",
        "golf",
        "hotel",
    ]
    return " ".join(f"The {words[i % len(words)]} value is number {i}." for i in range(count))


def test_chunk_document_produces_multiple_chunks():
    text = _sentences(6)
    chunks = chunk_document(
        text,
        source="src",
        section="Sec",
        chunk_size=40,
        chunk_overlap=10,
        min_size=5,
    )
    assert len(chunks) > 1
    # chunk_index is gap-free and monotonically increasing from 0.
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunk_document_not_absurdly_over_budget():
    text = _sentences(8)
    chunk_size = 40
    chunks = chunk_document(
        text,
        source="src",
        section="Sec",
        chunk_size=chunk_size,
        chunk_overlap=10,
        min_size=5,
    )
    # A single sentence may overflow the budget, but never wildly: each chunk
    # holds at most one over-budget sentence plus an overlap seed.
    longest_sentence = max(len(s) for s in split_into_sentences(text))
    budget_ceiling = chunk_size + longest_sentence + 10
    for chunk in chunks:
        assert len(chunk.text) <= budget_ceiling


def test_chunk_document_applies_overlap():
    text = _sentences(6)
    overlap = 12
    chunks = chunk_document(
        text,
        source="src",
        section="Sec",
        chunk_size=40,
        chunk_overlap=overlap,
        min_size=5,
    )
    assert len(chunks) >= 2
    # Consecutive chunks share some tail text: the start of chunk N+1 contains a
    # fragment carried over from the end of chunk N.
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        seed = prev.text[-overlap:].strip()
        assert seed
        assert seed in nxt.text


def test_chunk_document_drops_chunks_below_min_size():
    # A lone tiny trailing sentence must be dropped, not emitted as a chunk.
    text = "This first sentence is comfortably above the minimum size threshold. Hi."
    chunks = chunk_document(
        text,
        source="src",
        section="Sec",
        chunk_size=70,
        chunk_overlap=0,
        min_size=20,
    )
    for chunk in chunks:
        assert len(chunk.text) >= 20
    assert all(chunk.text != "Hi." for chunk in chunks)


def test_chunk_document_drops_everything_when_all_too_small():
    chunks = chunk_document(
        "Tiny. Bit.",
        source="src",
        section="Sec",
        chunk_size=100,
        chunk_overlap=0,
        min_size=50,
    )
    assert chunks == []


def test_save_then_load_roundtrip(tmp_path, sample_chunks):
    path = tmp_path / "chunks.json"
    save_chunks(sample_chunks, str(path))
    assert path.exists()

    loaded = load_chunks(str(path))
    assert loaded == sample_chunks
    assert all(isinstance(c, TextChunk) for c in loaded)


def test_save_creates_parent_directories(tmp_path, sample_chunks):
    path = tmp_path / "nested" / "deeper" / "chunks.json"
    save_chunks(sample_chunks, str(path))
    assert path.exists()
    assert load_chunks(str(path)) == sample_chunks


def test_load_missing_file_returns_empty(tmp_path):
    missing = tmp_path / "does_not_exist.json"
    assert load_chunks(str(missing)) == []
