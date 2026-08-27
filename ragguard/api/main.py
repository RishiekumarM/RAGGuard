"""ragguard/api/main.py — FastAPI application entry point."""
import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

from ragguard.api.routes import chat, session, upload
from ragguard.api.schemas import HealthResponse

# ── Logging setup ─────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)

# ── FastAPI app ────────────────────────────────────────────────────────
app = FastAPI(
    title="RAGGuard",
    description=(
        "## RAGGuard v2\n\n"
        "General-purpose RAG chatbot with layered security defense.\n\n"
        "### Quick start\n"
        "1. `POST /session/new` → get a session_id\n"
        "2. `POST /session/{id}/upload` → upload your documents\n"
        "3. `POST /session/{id}/chat` → ask a question\n"
        "4. `GET /session/{id}/history` → fetch full chat history\n"
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── Register routers ───────────────────────────────────────────────────
app.include_router(session.router)
app.include_router(upload.router)
app.include_router(chat.router)

# ── UI + health ────────────────────────────────────────────────────────
_UI_PATH = Path(__file__).parent.parent.parent / "ui" / "index.html"


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    """Serve the HTML/CSS/JS single-page UI."""
    if not _UI_PATH.exists():
        return JSONResponse(
            {"error": "UI not found. Make sure ui/index.html exists."},
            status_code=404,
        )
    return FileResponse(str(_UI_PATH), media_type="text/html")


@app.get("/health", response_model=HealthResponse, tags=["Meta"])
def health() -> HealthResponse:
    """Server health check."""
    return HealthResponse(status="ok", version="2.0.0")
