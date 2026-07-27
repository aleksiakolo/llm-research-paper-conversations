"""Reusable wrapper around a SentenceTransformer model."""

import numpy as np
from sentence_transformers import SentenceTransformer

_PROGRESS_THRESHOLD = 256


class Embedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name

        # Prefer Apple's MPS GPU; fall back to CPU since a missing/broken MPS
        # backend can fail in several unrelated ways.
        try:
            self.model = SentenceTransformer(model_name, device="mps")
            self.device = "mps"
        except Exception as error:
            print(f"[embedder] MPS unavailable ({error}); falling back to CPU.")
            self.model = SentenceTransformer(model_name, device="cpu")
            self.device = "cpu"

        print(f"[embedder] Loaded '{model_name}' on device '{self.device}'.")
        # get_sentence_embedding_dimension() can return None in some cases;
        # ensure we store an int (fallback to 0) to satisfy static typing.
        dim = self.model.get_sentence_embedding_dimension()
        self.dimension = int(dim) if dim is not None else 0

    def embed_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        show_progress = len(texts) > _PROGRESS_THRESHOLD

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )

        return embeddings.astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.astype(np.float32)

    def get_dimension(self) -> int:
        return self.dimension
