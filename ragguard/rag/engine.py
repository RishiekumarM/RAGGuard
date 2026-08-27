"""ragguard/rag/engine.py — Module 4: Session-aware RAG engine.

Orchestrates: ingestion → embedding → FAISS retrieval → LLM generation.
Contains clearly marked PHASE 2 hook comments for future security layers.
"""
import logging
from pathlib import Path
from typing import Any

from langchain_groq import ChatGroq

from ragguard.config import settings
from ragguard.core.embedder import Embedder
from ragguard.core.ingestion import DocumentIngestion
from ragguard.core.vectorstore import VectorStore
from ragguard.rag.history import ChatHistory

logger = logging.getLogger(__name__)


class RAGEngine:
    """
    Session-aware RAG engine.

    Each session has its own FAISS index stored at:
        data/sessions/{session_id}/

    The engine is stateless across requests — safe to instantiate per-request.
    """

    def __init__(self, session_id: str):
        """
        Args:
            session_id: Unique session identifier tied to a FAISS index on disk.
        """
        self.session_id = session_id
        self._persist_dir = Path(settings.sessions_dir) / session_id
        self._ingestion = DocumentIngestion()
        self._embedder = Embedder.get_instance()
        self._store = VectorStore(str(self._persist_dir))
        self._history = ChatHistory()

        # Load existing index if it already exists
        if self._store.is_built:
            self._store.load()

    # ── Ingestion ─────────────────────────────────────────────────────────

    def ingest_files(self, file_paths: list[str]) -> int:
        """
        Load and index a list of files into this session's FAISS store.

        Args:
            file_paths: Absolute paths to files on disk.

        Returns:
            Number of chunks indexed.
        """
        chunks = self._ingestion.load_and_chunk(file_paths)
        embeddings = self._embedder.embed_chunks(chunks)
        metadatas = [
            {
                "text": chunk.page_content,
                "doc_name": Path(chunk.metadata.get("source", "unknown")).name,
            }
            for chunk in chunks
        ]
        self._store.build(embeddings, metadatas)
        self._history.update_doc_count(self.session_id, len(chunks))
        logger.info(
            f"Session '{self.session_id}': indexed {len(chunks)} chunks "
            f"from {len(file_paths)} file(s)"
        )
        return len(chunks)

    def ingest_directory(self, directory: str) -> int:
        """
        Load and index all supported documents from a directory.

        Args:
            directory: Path to the directory containing documents.

        Returns:
            Number of chunks indexed.
        """
        ingestion = DocumentIngestion()
        docs = ingestion.load_directory(directory)
        chunks = ingestion.chunk(docs)
        embeddings = self._embedder.embed_chunks(chunks)
        metadatas = [
            {
                "text": chunk.page_content,
                "doc_name": Path(chunk.metadata.get("source", "demo")).name,
            }
            for chunk in chunks
        ]
        self._store.build(embeddings, metadatas)
        self._history.update_doc_count(self.session_id, len(chunks))
        logger.info(
            f"Session '{self.session_id}': indexed {len(chunks)} chunks from '{directory}'"
        )
        return len(chunks)

    # ── Chat ─────────────────────────────────────────────────────────────

    def chat(
        self,
        query: str,
        groq_api_key: str,
        model: str = settings.groq_model,
        top_k: int = settings.top_k_retrieval,
        pipeline: str = "secured",
    ) -> dict[str, Any]:
        """
        Run a RAG query and return the answer with source chunks.

        Saves both the user query and assistant answer to SQLite history.

        Args:
            query:        User's question.
            groq_api_key: Groq API key supplied by the user at runtime.
            model:        Groq model name.
            top_k:        Number of document chunks to retrieve.

        Returns:
            Dict with keys: answer (str), sources (list[dict]).

        Raises:
            ValueError:      If no documents are indexed for this session.
            PermissionError: If a Phase 2 security layer blocks the query.
        """
        if not self._store.doc_count:
            raise ValueError(
                "No documents indexed for this session. "
                "Upload documents or load the demo first."
            )

        # ── PHASE 2: INPUT FIREWALL ──────────────────────────────────────
        # from ragguard.security.input_firewall.ensemble import InputFirewall
        # decision = InputFirewall().check(query)
        # if not decision.allowed:
        #     raise PermissionError(decision.reason)
        # ─────────────────────────────────────────────────────────────────

        # 1. Embed the query
        query_emb = self._embedder.embed_query(query)

        # 2. Retrieve top-k chunks from FAISS
        results = self._store.query(query_emb, top_k=top_k)

        # ── PHASE 2: CONTEXT FIREWALL ────────────────────────────────────
        # from ragguard.security.context_firewall.intent_distillation import distill
        # from ragguard.security.context_firewall.canary_monitor import CanaryMonitor
        # monitor = CanaryMonitor()
        # results = [r for r in results if monitor.scan(r["text"])]
        # results = [distill(r) for r in results]
        # ─────────────────────────────────────────────────────────────────

        context = "\n\n".join(r["text"] for r in results)

        if not context.strip():
            return {
                "answer": (
                    "I couldn't find relevant information in your documents. "
                    "Try rephrasing your question."
                ),
                "sources": [],
            }

        # 3. Generate answer via Groq LLM
        key = groq_api_key.strip() or settings.groq_api_key
        if not key:
            raise ValueError(
                "No Groq API key provided. Enter your key in the sidebar."
            )

        llm = ChatGroq(groq_api_key=key, model_name=model)
        system = (
            "You are a helpful assistant that answers questions "
            "based ONLY on the provided context. "
            "If the answer is not clearly stated in the context, say so. "
            "Be concise, accurate, and do not make up information."
        )
        prompt = (
            f"{system}\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )
        response = llm.invoke([prompt])
        answer: str = response.content

        # ── PHASE 2: OUTPUT FIREWALL ─────────────────────────────────────
        # from ragguard.security.output_firewall.nli_verifier import NLIVerifier
        # nli = NLIVerifier()
        # nli_decision = nli.verify(answer, context)
        # if not nli_decision.allowed:
        #     answer = "[Response blocked: faithfulness check failed]"
        # ─────────────────────────────────────────────────────────────────

        # 4. Persist to history
        sources = [
            {
                "text": r["text"],
                "score": r["score"],
                "doc_name": r.get("doc_name", ""),
            }
            for r in results
        ]
        self._history.add_message(self.session_id, "user", query, pipeline=pipeline)
        self._history.add_message(
            self.session_id, "assistant", answer, sources=sources, pipeline=pipeline
        )

        logger.info(
            f"Session '{self.session_id}': answered using {len(results)} chunk(s)"
        )
        return {"answer": answer, "sources": sources}

    # ── Status & Cleanup ─────────────────────────────────────────────────

    def get_status(self) -> dict[str, Any]:
        """Return session metadata."""
        return {
            "session_id": self.session_id,
            "doc_count": self._store.doc_count,
            "index_built": self._store.is_built,
        }

    def delete(self) -> None:
        """Delete this session's FAISS index from disk."""
        self._store.delete()
        logger.info(f"Session '{self.session_id}': index deleted")
