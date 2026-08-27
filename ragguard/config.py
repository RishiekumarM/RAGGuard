"""
ragguard/config.py — Single source of truth for all configuration.

No magic numbers anywhere else in the codebase.
All values can be overridden via environment variables or .env file.
"""
from pydantic_settings import BaseSettings
from pydantic import ConfigDict


class Settings(BaseSettings):
    # ── LLM ───────────────────────────────────────────────────────────
    # Server-side fallback key used for demo mode only.
    # At runtime, users supply their own key per chat request.
    groq_api_key: str = ""
    groq_model: str = "groq/compound"

    # ── Embedding ─────────────────────────────────────────────────────
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # ── FAISS / Sessions ──────────────────────────────────────────────
    sessions_dir: str = "data/sessions"
    top_k_retrieval: int = 5

    # ── Chat History (SQLite) ─────────────────────────────────────────
    db_path: str = "data/ragguard.db"

    # ── Chunking ──────────────────────────────────────────────────────
    chunk_size: int = 500
    chunk_overlap: int = 50

    # ── Demo Documents ────────────────────────────────────────────────
    demo_docs_dir: str = "data/demo"

    # ── Phase 2: SVM Classifier ───────────────────────────────────────
    svm_model_path: str = "data/models/svm_classifier.pkl"
    svm_vectorizer_path: str = "data/models/svm_vectorizer.pkl"
    svm_attack_threshold: float = 0.35   # tuned in training: recall=0.94, ROC-AUC=0.9654

    # ── Phase 2: Autoencoder ──────────────────────────────────────────
    ae_model_path: str = "data/models/autoencoder.pt"
    ae_reconstruction_threshold: float = 0.00126  # trained: mean_safe_mse + 3*std → 100% safe precision

    # ── Phase 2: Ensemble ─────────────────────────────────────────────
    ensemble_strategy: str = "any"  # "any" = block if ANY model flags

    # ── Phase 2: NLI Verifier ─────────────────────────────────────────
    nli_model: str = "MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c"
    nli_faithfulness_threshold: float = 0.70

    # ── Phase 2: Red Team ─────────────────────────────────────────────
    tap_max_iterations: int = 20
    tap_branch_factor: int = 3
    tap_success_threshold: float = 8.0

    # ── Phase 2: Canary ───────────────────────────────────────────────
    canary_prefix: str = "CNRY"
    canary_entropy_bytes: int = 8

    model_config = ConfigDict(env_file=".env")


settings = Settings()
