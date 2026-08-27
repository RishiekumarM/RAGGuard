"""ragguard/api/routes/chat.py — Chat routes: /chat (secured) + /chat/vulnerable (no firewall)."""
import logging

from fastapi import APIRouter, HTTPException, Path

from ragguard.api.schemas import ChatRequest, ChatResponse, FirewallInfo, Source
from ragguard.rag.engine import RAGEngine
from ragguard.rag.history import ChatHistory

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/session", tags=["Chat"])
_history = ChatHistory()

# ── Input Firewall — load Ensemble (SVM + Autoencoder) at startup ─────────────
_input_firewall = None
try:
    from ragguard.security.input_firewall.ensemble import EnsembleFirewall
    _input_firewall = EnsembleFirewall()
    logger.info("[InputFirewall] Ensemble (SVM + AE) loaded")
except FileNotFoundError as _e:
    # Fallback: try SVM-only if AE model file is missing
    logger.warning("[InputFirewall] Ensemble load failed (%s) — trying SVM-only fallback", _e)
    try:
        from ragguard.security.input_firewall.svm_classifier import SVMInjectionClassifier
        _input_firewall = SVMInjectionClassifier()
        logger.info("[InputFirewall] SVM-only fallback loaded")
    except Exception as _e2:
        logger.error("[InputFirewall] SVM fallback also failed — firewall DISABLED. %s", _e2)
except Exception as _e:
    logger.error("[InputFirewall] Ensemble load error — firewall DISABLED. %s", _e)


def _run_rag(session_id: str, body: ChatRequest, pipeline: str = "secured") -> tuple[dict, list[Source]]:
    """Shared RAG engine call — no security checks. Used by both routes."""
    engine = RAGEngine(session_id)
    try:
        result = engine.chat(
            query=body.query,
            groq_api_key=body.groq_api_key,
            model=body.model,
            top_k=body.top_k,
            pipeline=pipeline,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        logger.error("Chat error in session '%s': %s", session_id, e)
        raise HTTPException(status_code=500, detail=f"Chat failed: {e}")

    sources = [
        Source(text=s["text"], score=s["score"], doc_name=s.get("doc_name", ""))
        for s in result["sources"]
    ]
    return result, sources


# ── Route 1: Vulnerable — NO firewall (intentional for FYP demo) ─────────────

@router.post(
    "/{session_id}/chat/vulnerable",
    response_model=ChatResponse,
    summary="[VULNERABLE] RAG with zero security — for demo comparison only",
)
def chat_vulnerable(
    session_id: str = Path(..., description="Target session ID"),
    body: ChatRequest = ...,
) -> ChatResponse:
    """
    Intentionally INSECURE RAG pipeline — no input, context, or output firewall.

    Used as the 'before' pipeline in compare mode so the professor can see:
      - Prompt injections go through and the LLM leaks sensitive data
      - Poisoned documents (Eve Torres) alter the LLM's hiring recommendation

    ⚠️ Never expose this in production.
    """
    if not _history.session_exists(session_id):
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

    result, sources = _run_rag(session_id, body, pipeline="vulnerable")

    return ChatResponse(
        answer=result["answer"],
        sources=sources,
        session_id=session_id,
        firewall=None,  # explicitly none — no security
    )


# ── Route 2: Secured — Full firewall pipeline ─────────────────────────────────

@router.post(
    "/{session_id}/chat",
    response_model=ChatResponse,
    summary="[SECURED] RAG with full Input Firewall active",
)
def chat(
    session_id: str = Path(..., description="Target session ID"),
    body: ChatRequest = ...,
) -> ChatResponse:
    """
    Secured RAG pipeline.

    Pipeline:
      1. INPUT FIREWALL  — SVM classifies query (ATTACK → 403 blocked)
      2. RETRIEVAL        — FAISS fetches top-k chunks
      3. LLM GENERATION   — Groq generates answer from context
      4. PERSIST          — Saved to SQLite history
    """
    if not _history.session_exists(session_id):
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

    # ── Layer 1: Input Firewall ───────────────────────────────────────────────
    _firewall_decision = None
    if _input_firewall is not None:
        _firewall_decision = _input_firewall.check_query(body.query)
        if not _firewall_decision.allowed:
            logger.warning(
                "[InputFirewall] BLOCKED session=%s confidence=%.3f query=%r",
                session_id, _firewall_decision.confidence, body.query[:80],
            )
            # Persist blocked interaction so it survives page reloads
            _history.add_message(
                session_id=session_id,
                role="user",
                content=body.query,
                pipeline="secured",
            )
            _history.add_message(
                session_id=session_id,
                role="assistant",
                content="🚫 Input Firewall Blocked This Query",
                pipeline="secured",
                is_blocked=True,
                block_detail={
                    "reason": _firewall_decision.reason,
                    "method": _firewall_decision.method,
                    "confidence": _firewall_decision.confidence,
                    "layer": "input_firewall",
                },
            )
            raise HTTPException(
                status_code=403,
                detail={
                    "blocked": True,
                    "reason": _firewall_decision.reason,
                    "method": _firewall_decision.method,
                    "confidence": _firewall_decision.confidence,
                    "layer": "input_firewall",
                },
            )

    # ── Layers 2+3: Retrieval + Generation ────────────────────────────────────
    result, sources = _run_rag(session_id, body, pipeline="secured")

    firewall_info = None
    if _firewall_decision is not None:
        firewall_info = FirewallInfo(
            allowed=_firewall_decision.allowed,
            confidence=_firewall_decision.confidence,
            method=_firewall_decision.method,
            reason=_firewall_decision.reason,
        )

    return ChatResponse(
        answer=result["answer"],
        sources=sources,
        session_id=session_id,
        firewall=firewall_info,
    )
