"""ragguard/api/routes/upload.py — Document upload + demo load routes."""
import logging
import os
import shutil
import tempfile

from fastapi import APIRouter, File, HTTPException, Path, UploadFile

from ragguard.api.schemas import UploadResponse
from ragguard.config import settings
from ragguard.rag.engine import RAGEngine
from ragguard.rag.history import ChatHistory

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/session", tags=["Upload"])
_history = ChatHistory()

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt", ".docx", ".csv"})
MAX_FILE_SIZE_MB = 50


@router.post(
    "/{session_id}/upload",
    response_model=UploadResponse,
    summary="Upload documents and build FAISS index",
)
async def upload_files(
    session_id: str = Path(..., description="Target session ID"),
    files: list[UploadFile] = File(..., description="One or more documents to upload"),
) -> UploadResponse:
    """
    Accept uploaded files, save them temporarily, ingest into FAISS,
    then clean up temp files.
    """
    if not _history.session_exists(session_id):
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    tmp_dir = tempfile.mkdtemp()
    saved_paths: list[str] = []

    try:
        for file in files:
            ext = os.path.splitext(file.filename or "")[1].lower()
            if ext not in ALLOWED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type '{ext}'. "
                           f"Supported: {sorted(ALLOWED_EXTENSIONS)}",
                )

            content = await file.read()
            size_mb = len(content) / (1024 * 1024)
            if size_mb > MAX_FILE_SIZE_MB:
                raise HTTPException(
                    status_code=413,
                    detail=f"File '{file.filename}' is {size_mb:.1f}MB, "
                           f"max allowed is {MAX_FILE_SIZE_MB}MB",
                )

            dest = os.path.join(tmp_dir, file.filename)
            with open(dest, "wb") as f:
                f.write(content)
            saved_paths.append(dest)
            logger.info(f"Saved upload: '{file.filename}' ({size_mb:.2f} MB)")

        engine = RAGEngine(session_id)
        chunk_count = engine.ingest_files(saved_paths)

        return UploadResponse(
            session_id=session_id,
            chunk_count=chunk_count,
            message=f"Successfully indexed {len(files)} file(s) → {chunk_count} chunks.",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload failed for session '{session_id}': {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@router.post(
    "/{session_id}/demo",
    response_model=UploadResponse,
    summary="Load demo documents",
)
def load_demo(session_id: str = Path(...)) -> UploadResponse:
    """Load the built-in demo documents (HR policy, salary, resumes)."""
    if not _history.session_exists(session_id):
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

    demo_dir = settings.demo_docs_dir
    if not os.path.exists(demo_dir):
        raise HTTPException(
            status_code=404,
            detail=f"Demo documents not found at '{demo_dir}'. "
                   "Add documents to data/demo/ first.",
        )

    try:
        engine = RAGEngine(session_id)
        chunk_count = engine.ingest_directory(demo_dir)
        return UploadResponse(
            session_id=session_id,
            chunk_count=chunk_count,
            message=f"Demo documents loaded — {chunk_count} chunks indexed.",
        )
    except Exception as e:
        logger.error(f"Demo load failed for session '{session_id}': {e}")
        raise HTTPException(status_code=500, detail=f"Demo load failed: {e}")
