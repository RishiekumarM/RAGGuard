"""ragguard/api/schemas.py — Pydantic request/response models.

The API layer is the ONLY place that knows about HTTP and Pydantic.
Core modules are framework-agnostic.
"""
from pydantic import BaseModel, Field


class NewSessionResponse(BaseModel):
    session_id: str


class SessionInfo(BaseModel):
    id: str
    name: str
    doc_count: int
    created_at: str
    message_count: int


class UploadResponse(BaseModel):
    session_id: str
    chunk_count: int
    message: str


class FirewallInfo(BaseModel):
    """Firewall decision included in every successful chat response."""
    allowed: bool
    confidence: float
    method: str
    reason: str


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000, description="User's question")
    groq_api_key: str = Field(default="", description="User-supplied Groq API key")
    model: str = Field(default="groq/compound", description="Groq model name")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of chunks to retrieve")


class Source(BaseModel):
    text: str
    score: float
    doc_name: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    session_id: str
    firewall: FirewallInfo | None = None   # SVM decision — None if firewall not loaded


class HistoryMessage(BaseModel):
    role: str
    content: str
    sources: list[Source] = []
    timestamp: str
    pipeline: str = "secured"
    is_blocked: bool = False
    block_detail: dict | None = None


class DeleteResponse(BaseModel):
    message: str


class HealthResponse(BaseModel):
    status: str
    version: str
