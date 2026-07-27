"""FAISS vector store over TextChunk objects."""

import json
import os

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.indexing.chunker import TextChunk

_BATCH_SIZE = 64
_PROGRESS_EVERY = 500


class FaissStore:
    def __init__(self, embedding_model_name: str):
        print(f"[faiss] Loading embedding model '{embedding_model_name}'...")
        self.model = SentenceTransformer(embedding_model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()

        # Inner product == cosine once vectors are L2-normalized. chunks[i]
        # corresponds to FAISS position i.
        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunks: list[TextChunk] = []

    def add_chunks(self, chunks: list[TextChunk]) -> None:
        if not chunks:
            print("[faiss] add_chunks called with no chunks; nothing to do.")
            return

        batches = []
        for start in range(0, len(chunks), _BATCH_SIZE):
            batch = chunks[start : start + _BATCH_SIZE]
            texts = [chunk.text for chunk in batch]
            batches.append(self.model.encode(texts, convert_to_numpy=True))

            if start % _PROGRESS_EVERY == 0:
                print(f"[faiss] Embedded {start + len(batch)}/{len(chunks)} chunks...")

        embeddings = np.vstack(batches).astype(np.float32)
        # Ensure contiguous memory layout and 2D array for FAISS
        embeddings = np.ascontiguousarray(embeddings)
        if embeddings.size == 0:
            print("[faiss] No embeddings to add; aborting add.")
            return
        faiss.normalize_L2(embeddings)  # in-place; required for cosine via IP
        # faiss monkey-patches a friendlier add(x) onto the class at runtime, which
        # type-checkers can't see; they only see the raw SWIG add(n, x) signature.
        self.index.add(x=embeddings)  # pyright: ignore[reportCallIssue]
        self.chunks.extend(chunks)
        print(f"[faiss] Index now holds {len(self.chunks)} chunks.")

    def search(self, query: str, k: int) -> list[tuple[TextChunk, float]]:
        query_vec = self.model.encode([query], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(query_vec)
        # Same monkey-patching situation as add() above: faiss's real search(x, k)
        # is patched in at runtime, so the type-checker only sees the raw signature.
        distances, indices = self.index.search(  # pyright: ignore[reportCallIssue]
            query_vec.reshape(1, -1), k
        )

        # FAISS returns -1 for empty slots when k exceeds the index size.
        results = []
        for idx, dist in zip(indices[0], distances[0], strict=False):
            if 0 <= idx < len(self.chunks):
                results.append((self.chunks[idx], float(dist)))
        return results

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)

        faiss.write_index(self.index, f"{directory}/index.faiss")

        with open(f"{directory}/chunks.json", "w") as handle:
            json.dump([chunk.to_dict() for chunk in self.chunks], handle, indent=2)

        # The "embedding_model" key stores the dimension, per the config schema.
        config = {"embedding_model": self.dimension, "num_chunks": len(self.chunks)}
        with open(f"{directory}/config.json", "w") as handle:
            json.dump(config, handle, indent=2)

        print(f"[faiss] Saved index ({len(self.chunks)} chunks) -> {directory}")

    def load(self, directory: str) -> None:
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
