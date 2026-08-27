"""ragguard/api/routes/session.py — Session CRUD routes."""
import uuid
import logging

from fastapi import APIRouter, HTTPException

from ragguard.api.schemas import (
    DeleteResponse,
    HistoryMessage,
    NewSessionResponse,
    SessionInfo,
)
from ragguard.rag.engine import RAGEngine
from ragguard.rag.history import ChatHistory

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/session", tags=["Session"])
_history = ChatHistory()


@router.post("/new", response_model=NewSessionResponse, summary="Create a new chat session")
def new_session(name: str = "New Chat") -> NewSessionResponse:
    """Create a new session and return its ID."""
    session_id = str(uuid.uuid4())[:8]
    _history.create_session(session_id, name)
    logger.info(f"New session: {session_id} ({name})")
    return NewSessionResponse(session_id=session_id)


@router.get("/list", response_model=list[SessionInfo], summary="List all sessions")
def list_sessions() -> list[SessionInfo]:
    """Return all sessions ordered by creation time (newest first)."""
    return [SessionInfo(**s) for s in _history.list_sessions()]


@router.get(
    "/{session_id}/history",
    response_model=list[HistoryMessage],
    summary="Get chat history for a session",
)
def get_history(session_id: str, pipeline: str | None = None) -> list[HistoryMessage]:
    """Return all messages for a session in chronological order."""
    if not _history.session_exists(session_id):
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    messages = _history.get_history(session_id, pipeline=pipeline)
    return [HistoryMessage(**m) for m in messages]


@router.delete("/{session_id}", response_model=DeleteResponse, summary="Delete a session")
def delete_session(session_id: str) -> DeleteResponse:
    """Delete a session, its FAISS index, and all chat history."""
    if not _history.session_exists(session_id):
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    engine = RAGEngine(session_id)
    engine.delete()
    _history.delete_session(session_id)
    return DeleteResponse(message=f"Session '{session_id}' deleted successfully")


@router.post("/verify_key", summary="Verify Groq API Key")
def verify_key(body: dict) -> dict:
    """Verify that the provided Groq API key is valid."""
    key = (body.get("api_key") or "").strip()
    if not key:
        raise HTTPException(status_code=400, detail="API Key is required")
    try:
        from groq import Groq
        client = Groq(api_key=key)
        # Fast auth check via models endpoint — consumes 0 tokens & doesn't hit model rate limits
        client.models.list()
        return {"status": "success", "message": "API key verified successfully for both Normal and Compare mode"}
    except Exception as e:
        logger.error(f"API Key verification failed: {e}")
        raise HTTPException(status_code=400, detail=f"Invalid API Key: {e}")

