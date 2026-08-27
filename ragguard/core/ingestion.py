"""ragguard/core/ingestion.py — Module 1: Load and chunk documents.

Single responsibility: Load files from disk → split into chunks.
No embedding, no security logic here.
"""
import logging
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    Docx2txtLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ragguard.config import settings

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt", ".docx", ".csv"})


class DocumentIngestion:
    """Loads, parses, and chunks documents from disk."""

    def __init__(
        self,
        chunk_size: int = settings.chunk_size,
        chunk_overlap: int = settings.chunk_overlap,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )

    def load_file(self, file_path: str) -> list[Any]:
        """
        Load a single file and return a list of LangChain Document objects.

        Args:
            file_path: Absolute or relative path to the file.

        Returns:
            List of LangChain Document objects (one per page/row).

        Raises:
            ValueError: If the file extension is not supported.
            RuntimeError: If loading fails.
        """
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )

        try:
            loader = _get_loader(ext, path)
            docs = loader.load()
            logger.info(f"Loaded {len(docs)} page(s) from '{path.name}'")
            return docs
        except Exception as e:
            logger.error(f"Failed to load '{path.name}': {e}")
            raise RuntimeError(f"Could not load '{path.name}': {e}") from e

    def load_directory(self, directory: str) -> list[Any]:
        """
        Load all supported files from a directory (recursive).

        Args:
            directory: Path to the directory.

        Returns:
            Combined list of all LangChain Documents found.
        """
        dir_path = Path(directory)
        all_docs: list[Any] = []

        for ext in SUPPORTED_EXTENSIONS:
            for file_path in sorted(dir_path.rglob(f"*{ext}")):
                try:
                    docs = self.load_file(str(file_path))
                    all_docs.extend(docs)
                except Exception as e:
                    logger.warning(f"Skipping '{file_path.name}': {e}")

        logger.info(f"Loaded {len(all_docs)} document(s) from '{directory}'")
        return all_docs

    def chunk(self, documents: list[Any]) -> list[Any]:
        """
        Split a list of LangChain Documents into smaller chunks.

        Args:
            documents: Raw LangChain Documents.

        Returns:
            List of chunk Documents with preserved metadata.
        """
        chunks = self._splitter.split_documents(documents)
        logger.info(f"Split {len(documents)} document(s) into {len(chunks)} chunk(s)")
        return chunks

    def load_and_chunk(self, file_paths: list[str]) -> list[Any]:
        """
        Convenience method: load a list of files and return their chunks.

        Args:
            file_paths: List of absolute/relative file paths.

        Returns:
            Flat list of chunk Documents ready for embedding.
        """
        all_docs: list[Any] = []
        for fp in file_paths:
            docs = self.load_file(fp)
            all_docs.extend(docs)
        return self.chunk(all_docs)


def _get_loader(ext: str, path: Path) -> Any:
    """Return the appropriate LangChain loader for the file extension."""
    match ext:
        case ".pdf":
            return PyPDFLoader(str(path))
        case ".txt":
            return TextLoader(str(path), encoding="utf-8")
        case ".docx":
            return Docx2txtLoader(str(path))
        case ".csv":
            return CSVLoader(str(path))
        case _:
            raise ValueError(f"No loader for extension: {ext}")
