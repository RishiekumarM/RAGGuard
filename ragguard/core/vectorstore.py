"""ragguard/core/vectorstore.py — Module 3: FAISS flat-L2 index.

Single responsibility: store vectors on disk, retrieve nearest neighbours.
No embedding, no document loading, no security logic here.
"""
import logging
import pickle
import shutil
from pathlib import Path

import faiss
import numpy as np

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Manages a FAISS IndexFlatL2 index with associated metadata.

    Each session gets its own VectorStore backed by a directory on disk.
    The index and metadata are saved together so they survive restarts.
    """

    def __init__(self, persist_dir: str):
        """
        Args:
            persist_dir: Directory where faiss.index and metadata.pkl live.
        """
        self._dir = Path(persist_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index: faiss.Index | None = None
        self._metadata: list[dict] = []

    # ── Properties ──────────────────────────────────────────────────────

    @property
    def _index_path(self) -> Path:
        return self._dir / "faiss.index"

    @property
    def _meta_path(self) -> Path:
        return self._dir / "metadata.pkl"

    @property
    def doc_count(self) -> int:
        """Number of vectors currently in the index."""
        return len(self._metadata)

    @property
    def is_built(self) -> bool:
        """True if a persisted index exists on disk."""
        return self._index_path.exists() and self._meta_path.exists()

    # ── Public API ───────────────────────────────────────────────────────

    def build(self, embeddings: np.ndarray, metadatas: list[dict]) -> None:
        """
        Build a new FAISS index from scratch and persist it to disk.

        Args:
            embeddings: Float32 array of shape (N, dim).
            metadatas:  List of N dicts, one per vector (must contain "text").

        Raises:
            ValueError: If embeddings and metadatas have different lengths.
        """
        if embeddings.shape[0] != len(metadatas):
            raise ValueError(
                f"embeddings ({embeddings.shape[0]}) and "
                f"metadatas ({len(metadatas)}) must have equal length"
            )
        dim = embeddings.shape[1]
        self._index = faiss.IndexFlatL2(dim)
        self._index.add(embeddings)
        self._metadata = list(metadatas)
        self._save()
        logger.info(
            f"Built FAISS index: {len(metadatas)} vectors → {self._dir}"
        )

    def load(self) -> None:
        """
        Load a persisted FAISS index from disk into memory.

        Raises:
            FileNotFoundError: If no index exists at persist_dir.
        """
        if not self.is_built:
            raise FileNotFoundError(
                f"No FAISS index found at '{self._dir}'. "
                "Call build() first or upload documents."
            )
        self._index = faiss.read_index(str(self._index_path))
        with open(self._meta_path, "rb") as f:
            self._metadata = pickle.load(f)
        logger.info(
            f"Loaded FAISS index: {len(self._metadata)} vectors from {self._dir}"
        )

    def query(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict]:
        """
        Find the top-k nearest vectors to the query.

        Args:
            query_embedding: Float32 array of shape (1, dim).
            top_k:           Number of results to return.

        Returns:
            List of dicts with keys: text, score, doc_name, + any extra metadata.

        Raises:
            RuntimeError: If the index is not loaded.
        """
        if self._index is None:
            raise RuntimeError(
                "Index is not loaded. Call load() or build() first."
            )
        distances, indices = self._index.search(query_embedding, top_k)
        results: list[dict] = []
        for idx, dist in zip(indices[0], distances[0]):
            if 0 <= idx < len(self._metadata):
                result = dict(self._metadata[idx])
                result["score"] = float(dist)
                results.append(result)
        return results

    def delete(self) -> None:
        """Delete the persisted index files and the directory."""
        if self._dir.exists():
            shutil.rmtree(self._dir, ignore_errors=True)
            logger.info(f"Deleted FAISS index at {self._dir}")
        self._index = None
        self._metadata = []

    # ── Internal ─────────────────────────────────────────────────────────

    def _save(self) -> None:
        faiss.write_index(self._index, str(self._index_path))
        with open(self._meta_path, "wb") as f:
            pickle.dump(self._metadata, f)
