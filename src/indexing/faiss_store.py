"""
src/indexing/faiss_store.py
===========================
A self-contained FAISS vector store over TextChunk objects.

Why this exists:
    This is the native (non-LangChain) retrieval index. It owns three things
    that must stay in lock-step: the FAISS index, the parallel list of chunks
    (FAISS gives us integer positions, not metadata), and a small config file.
    Keeping them together behind one class means saving/loading is a single call
    and the position->chunk mapping can't drift.

    Self-contained by design: it loads its OWN SentenceTransformer rather than
    importing Embedder, so the store has no surprise dependencies and can be
    reasoned about (and pickled-to-disk) in isolation.

    Similarity choice: we use IndexFlatIP (inner product) and L2-normalize every
    vector before adding or searching. On unit vectors, inner product equals
    cosine similarity, which is what we want for semantic search and which keeps
    scores in a familiar [-1, 1] range.

    Path convention (do not break): the native store lives at
    faiss_indexes/{kb}/ (index.faiss, chunks.json, config.json). A separate
    LangChain index lives under faiss_indexes/{kb}/langchain/ and is owned by
    another module — this class never touches that subdirectory.
"""

import json
import os

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.indexing.chunker import TextChunk

# Embed in modest batches and report periodically so a large corpus doesn't look
# hung. 500 is frequent enough to reassure without spamming the console.
_BATCH_SIZE = 64
_PROGRESS_EVERY = 500


class FaissStore:
    """An inner-product FAISS index plus its parallel list of TextChunks."""

    def __init__(self, embedding_model_name: str):
        """Load the embedding model and start an empty cosine-similarity index."""
        print(f"[faiss] Loading embedding model '{embedding_model_name}'...")
        self.model = SentenceTransformer(embedding_model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()

        # Inner product == cosine once vectors are L2-normalized (we normalize
        # in add_chunks and search). chunks[i] corresponds to FAISS position i.
        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunks: list[TextChunk] = []

    def add_chunks(self, chunks: list[TextChunk]) -> None:
        """Embed each chunk's text and add the vectors to the index."""
        if not chunks:
            print("[faiss] add_chunks called with no chunks; nothing to do.")
            return

        batches = []
        for start in range(0, len(chunks), _BATCH_SIZE):
            batch = chunks[start : start + _BATCH_SIZE]
            texts = [chunk.text for chunk in batch]
            batches.append(self.model.encode(texts, convert_to_numpy=True))

            # Periodic heartbeat for large corpora.
            if start % _PROGRESS_EVERY == 0:
                print(f"[faiss] Embedded {start + len(batch)}/{len(chunks)} chunks...")

        embeddings = np.vstack(batches).astype(np.float32)
        faiss.normalize_L2(embeddings)  # in-place; required for cosine via IP
        self.index.add(embeddings)
        self.chunks.extend(chunks)
        print(f"[faiss] Index now holds {len(self.chunks)} chunks.")

    def search(self, query: str, k: int) -> list[tuple[TextChunk, float]]:
        """Return the k most similar (chunk, score) pairs for a query string."""
        query_vec = self.model.encode([query], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(query_vec)
        distances, indices = self.index.search(query_vec, k)

        # FAISS returns -1 for empty slots when k exceeds the index size, so we
        # guard the index range and skip anything out of bounds.
        results = []
        for idx, dist in zip(indices[0], distances[0], strict=False):
            if 0 <= idx < len(self.chunks):
                results.append((self.chunks[idx], float(dist)))
        return results

    def save(self, directory: str) -> None:
        """Persist the FAISS index, chunks, and config to a directory."""
        os.makedirs(directory, exist_ok=True)

        faiss.write_index(self.index, f"{directory}/index.faiss")

        with open(f"{directory}/chunks.json", "w") as handle:
            json.dump([chunk.to_dict() for chunk in self.chunks], handle, indent=2)

        # NOTE: the "embedding_model" key stores the DIMENSION, matching the
        # agreed config schema. Misleading name, but it's the contract.
        config = {"embedding_model": self.dimension, "num_chunks": len(self.chunks)}
        with open(f"{directory}/config.json", "w") as handle:
            json.dump(config, handle, indent=2)

        print(f"[faiss] Saved index ({len(self.chunks)} chunks) -> {directory}")

    def load(self, directory: str) -> None:
        """Load a previously saved index and its chunks from a directory."""
        index_path = f"{directory}/index.faiss"
        if not os.path.exists(index_path):
            print(f"[faiss] No index at {directory}.")
            print("[faiss] Fix: run `python cli/build_index.py --kb papers`")
            return

        self.index = faiss.read_index(index_path)

        with open(f"{directory}/chunks.json") as handle:
            records = json.load(handle)

        self.chunks = []
        for record in records:
            self.chunks.append(TextChunk.from_dict(record))

        print(f"[faiss] Loaded index ({len(self.chunks)} chunks) from {directory}")
