"""ragguard/core/embedder.py — Module 2: BAAI text → 384-dim vector.

Single responsibility: convert text strings to float32 numpy arrays.
No document loading, no FAISS, no security logic here.
"""
import logging

import numpy as np
from sentence_transformers import SentenceTransformer

from ragguard.config import settings

logger = logging.getLogger(__name__)


class Embedder:
    """
    Wraps BAAI/bge-small-en-v1.5 for producing 384-dimensional embeddings.

    Uses a module-level singleton pattern so the ~120MB model is loaded
    only once per server process, shared across all sessions.
    """

    _instance: "Embedder | None" = None

    def __init__(self, model_name: str = settings.embedding_model):
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        logger.info(f"Embedding model loaded: {model_name}")

    @classmethod
    def get_instance(cls) -> "Embedder":
        """
        Return the shared Embedder instance, creating it on first call.

        Returns:
            The singleton Embedder instance.
        """
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def embed(self, texts: list[str]) -> np.ndarray:
        """
        Embed a list of strings.

        Args:
            texts: Non-empty list of text strings.

        Returns:
            Float32 numpy array of shape (N, 384).

        Raises:
            ValueError: If texts is empty.
        """
        if not texts:
            raise ValueError("texts list must not be empty")
        embeddings = self._model.encode(texts, show_progress_bar=False)
        return embeddings.astype("float32")

    def embed_query(self, text: str) -> np.ndarray:
        """
        Embed a single query string.

        Args:
            text: Query string.

        Returns:
            Float32 numpy array of shape (1, 384).
        """
        return self.embed([text])

    def embed_chunks(self, chunks: list) -> np.ndarray:
        """
        Embed a list of LangChain Document chunks.

        Args:
            chunks: List of LangChain Document objects with .page_content.

        Returns:
            Float32 numpy array of shape (N, 384).
        """
        texts = [chunk.page_content for chunk in chunks]
        return self.embed(texts)
