"""Thin retrieval facade over the native (non-LangChain) FaissStore."""

from src.indexing.chunker import TextChunk
from src.indexing.faiss_store import FaissStore


class Retriever:
    def __init__(self, config, knowledge_base: str = "papers"):
        # Native store lives under faiss_indexes/{kb}/; the sibling /langchain
        # subdir is owned by chain.py and isn't touched here.
        index_dir = f"{config.index.faiss_dir}/{knowledge_base}"
        self.store = FaissStore(config.index.embedding_model)
        self.store.load(index_dir)
        self.top_k = config.index.top_k_retrieval
        self.ready = bool(self.store.chunks)

    def retrieve(self, query: str, k: int | None = None) -> list[tuple[TextChunk, float]]:
        k = k or self.top_k
        return self.store.search(query, k)

    def format_context(self, results: list[tuple[TextChunk, float]]) -> str:
        # [n] numbering matches OllamaClient.generate_with_context.
        blocks = [f"[{i + 1}] {chunk.text}" for i, (chunk, _score) in enumerate(results)]
        return "\n\n".join(blocks)

    def retrieve_texts(self, query: str, k: int | None = None) -> list[str]:
        return [chunk.text for chunk, _score in self.retrieve(query, k)]
