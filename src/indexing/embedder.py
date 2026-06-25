"""
src/indexing/embedder.py
========================
A thin, reusable wrapper around a SentenceTransformer model.

Why this exists:
    Several callers (exploratory notebooks, the retriever, evaluation scripts)
    need to turn text into vectors, and they should not each repeat the model
    loading, device selection, and float32 plumbing. This class centralizes that
    so the rest of the codebase asks for embeddings without caring how.

    Note: FaissStore deliberately does NOT use this wrapper — it loads its own
    SentenceTransformer to stay self-contained per its spec. This is the wrapper
    for everyone else.

    Apple Silicon detail: we try the "mps" backend (the GPU) and fall back to
    "cpu" if anything about that fails, because a slow CPU run beats a crash on
    machines or torch builds without working MPS.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

# Below this many texts, the progress bar is just noise, so we suppress it.
_PROGRESS_THRESHOLD = 256


class Embedder:
    """Loads one embedding model and produces float32 vectors from text."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """Load the model, preferring Apple's MPS GPU and falling back to CPU."""
        self.model_name = model_name

        # Try the GPU first. We catch broadly because a missing/broken MPS
        # backend can fail in several unrelated ways, and any of them should
        # quietly degrade to CPU rather than take down the caller.
        try:
            self.model = SentenceTransformer(model_name, device="mps")
            self.device = "mps"
        except Exception as error:
            print(f"[embedder] MPS unavailable ({error}); falling back to CPU.")
            self.model = SentenceTransformer(model_name, device="cpu")
            self.device = "cpu"

        print(f"[embedder] Loaded '{model_name}' on device '{self.device}'.")
        self.dimension = self.model.get_sentence_embedding_dimension()

    def embed_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Encode many texts into a 2D float32 array (one row per text)."""
        # Show a progress bar only for large inputs so short calls stay quiet.
        show_progress = len(texts) > _PROGRESS_THRESHOLD

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )

        # Callers normalize when they need cosine similarity; we stay neutral and
        # only guarantee dtype so downstream FAISS calls don't have to re-cast.
        return embeddings.astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        """Encode a single string into a 1D float32 vector."""
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.astype(np.float32)

    def get_dimension(self) -> int:
        """Return the embedding vector length for this model."""
        return self.dimension
