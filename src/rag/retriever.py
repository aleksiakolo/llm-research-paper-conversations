"""
src/rag/retriever.py
====================
A thin retrieval facade over the native (non-LangChain) FaissStore.

Why this exists:
    Two consumers want retrieval without LangChain's machinery: the evaluation
    harness (which measures recall/precision over raw chunks) and the combined
    "requests + OllamaClient" generation path. Both need the same three things —
    load the right index for a knowledge base, get back (chunk, score) pairs, and
    format those chunks into a prompt-ready context block. Rather than have each
    caller poke at FaissStore directly and reinvent context formatting, we centralize
    it here so the chunk-numbering convention ([1]/[2]) stays identical everywhere.

    This is the lower-level sibling of src/rag/chain.py: same index data, but it
    speaks TextChunk objects instead of LangChain Documents.
"""

from src.indexing.chunker import TextChunk
from src.indexing.faiss_store import FaissStore


class Retriever:
    """Loads a native FAISS index for one knowledge base and serves chunk lookups."""

    def __init__(self, config, knowledge_base: str = "papers"):
        """Load the FaissStore for `knowledge_base`; set self.ready if it has chunks."""
        # Native store path convention: faiss_indexes/{kb}/ (the sibling
        # /langchain subdir is owned by chain.py and is not touched here).
        index_dir = f"{config.index.faiss_dir}/{knowledge_base}"
        self.store = FaissStore(config.index.embedding_model)
        # load() prints its own fix-hint if the index file is absent, so we don't
        # duplicate that message — we just record whether anything actually loaded.
        self.store.load(index_dir)
        self.top_k = config.index.top_k_retrieval

        # `ready` lets callers branch cleanly (e.g. skip generation, show a hint)
        # without re-checking the filesystem or catching exceptions downstream.
        self.ready = bool(self.store.chunks)

    def retrieve(self, query: str, k: int = None) -> list[tuple[TextChunk, float]]:
        """Return the top-k (chunk, score) pairs for a query (defaults to config top_k)."""
        k = k or self.top_k
        return self.store.search(query, k)

    def format_context(self, results: list[tuple[TextChunk, float]]) -> str:
        """Render (chunk, score) pairs into a numbered, prompt-ready context block."""
        # Blank line between chunks keeps boundaries visible to the model; the
        # [n] numbering matches OllamaClient.generate_with_context for consistency.
        blocks = [f"[{i + 1}] {chunk.text}" for i, (chunk, _score) in enumerate(results)]
        return "\n\n".join(blocks)

    def retrieve_texts(self, query: str, k: int = None) -> list[str]:
        """Return just the chunk texts for a query (convenience for generation)."""
        return [chunk.text for chunk, _score in self.retrieve(query, k)]
