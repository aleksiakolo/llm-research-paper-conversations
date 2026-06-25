"""Tests for src/indexing/faiss_store.py and src/indexing/embedder.py.

The model-loading tests are marked @pytest.mark.slow because they construct a
real SentenceTransformer ('all-MiniLM-L6-v2'). The load()-on-empty-dir test
needs no model and stays fast.
"""

import json

import numpy as np
import pytest

from src.indexing.embedder import Embedder
from src.indexing.faiss_store import FaissStore

_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_DIM = 384


@pytest.mark.slow
def test_search_returns_relevant_top_hit_and_bounded_scores(sample_chunks):
    store = FaissStore(_MODEL)
    store.add_chunks(sample_chunks)

    results = store.search("what is retrieval augmented generation", k=3)

    assert len(results) == 3
    top_chunk, top_score = results[0]
    text = top_chunk.text.lower()
    assert "retrieval" in text or "rag" in text
    assert top_chunk.chunk_id == "paperA__Introduction__0"

    for _chunk, score in results:
        assert isinstance(score, float)
        assert -1.01 <= score <= 1.01


@pytest.mark.slow
def test_save_then_load_preserves_top_hit_and_writes_config(sample_chunks, tmp_path):
    store = FaissStore(_MODEL)
    store.add_chunks(sample_chunks)

    query = "what is retrieval augmented generation"
    original_top, _ = store.search(query, k=3)[0]

    out_dir = tmp_path / "papers"
    store.save(str(out_dir))

    # Config file contract: 'embedding_model' holds the dimension, not a name.
    config = json.loads((out_dir / "config.json").read_text())
    assert config["embedding_model"] == _DIM
    assert config["num_chunks"] == 3

    assert (out_dir / "index.faiss").exists()
    assert (out_dir / "chunks.json").exists()

    fresh = FaissStore(_MODEL)
    fresh.load(str(out_dir))

    assert len(fresh.chunks) == 3
    reloaded_top, _ = fresh.search(query, k=3)[0]
    assert reloaded_top.chunk_id == original_top.chunk_id


def test_load_on_empty_directory_does_not_raise(tmp_path, monkeypatch):
    # Avoid loading any real model: stub SentenceTransformer in the module so
    # constructing FaissStore is cheap and offline.
    class _FakeModel:
        def get_sentence_embedding_dimension(self):
            return _DIM

    monkeypatch.setattr(
        "src.indexing.faiss_store.SentenceTransformer",
        lambda name: _FakeModel(),
    )

    store = FaissStore(_MODEL)
    empty_dir = tmp_path / "nothing_here"
    empty_dir.mkdir()

    # No index.faiss present: load() must return quietly, leaving an empty store.
    store.load(str(empty_dir))
    assert store.chunks == []


@pytest.mark.slow
def test_embedder_dimension_and_embed_texts_shape_and_dtype():
    embedder = Embedder(_MODEL)

    assert embedder.get_dimension() == _DIM

    vectors = embedder.embed_texts(["a", "b"])
    assert vectors.shape == (2, _DIM)
    assert vectors.dtype == np.float32
