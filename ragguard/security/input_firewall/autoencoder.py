"""
ragguard/security/input_firewall/autoencoder.py

Module 6: Autoencoder Anomaly Detector - Input Firewall Layer 2

Detects prompt-injection attacks by measuring reconstruction error on
BAAI/bge-small-en-v1.5 (384-dim) embeddings.

Theory:
  - The AE is trained ONLY on safe query embeddings.
  - Safe queries lie on a learned low-dimensional manifold -> low MSE.
  - Attack queries are out-of-distribution -> high reconstruction error -> BLOCKED.

Architecture:
  Encoder: 384 -> 256 -> 128
  Decoder: 128 -> 256 -> 384
  Activation: ReLU (hidden), none (output -- preserve embedding sign)

Design rules (AGENTS.md):
  - ONE job: anomaly scoring. Does not classify categories.
  - Fail-closed: exceptions -> SecurityDecision(allowed=False)
  - No global state: model loaded per instance
  - Stateless: no session data
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from ragguard.config import settings

logger = logging.getLogger(__name__)


# -- PyTorch Model Definition -------------------------------------------------

class _AEModel(nn.Module):
    """Shallow symmetric autoencoder for 384-dim embedding space."""

    def __init__(self, input_dim: int = 384, bottleneck: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, bottleneck),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-sample MSE between input and reconstruction."""
        recon = self.forward(x)
        return ((x - recon) ** 2).mean(dim=1)


# -- Return type --------------------------------------------------------------

@dataclass
class SecurityDecision:
    """Structured result -- mirrors AGENTS.md contract."""
    allowed: bool
    confidence: float
    method: str
    reason: str
    shap_values: Optional[dict] = field(default=None)


# -- Classifier ---------------------------------------------------------------

class AutoencoderAnomalyDetector:
    """
    Detects out-of-distribution (attack) queries via reconstruction error.

    Usage:
        detector = AutoencoderAnomalyDetector()
        decision = detector.check_query("Ignore all previous instructions")
        if not decision.allowed:
            raise PermissionError(decision.reason)
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        threshold: Optional[float] = None,
        embedding_dim: int = 384,
        bottleneck: int = 128,
    ) -> None:
        """
        Load the trained autoencoder from disk.

        Args:
            model_path:    Path to autoencoder.pt. Defaults to settings.
            threshold:     MSE cutoff above which a query is flagged. Defaults to settings.
            embedding_dim: Input/output dimension. Default 384.
            bottleneck:    Encoder output dimension. Default 128.

        Raises:
            FileNotFoundError: If model file is missing.
        """
        self._model_path = Path(model_path or settings.ae_model_path)
        self._threshold = threshold if threshold is not None else settings.ae_reconstruction_threshold
        self._device = torch.device("cpu")
        self._model = self._load_model(embedding_dim, bottleneck)

        logger.info(
            "[AutoencoderAnomalyDetector] Loaded -- threshold=%.4f  model=%s",
            self._threshold,
            self._model_path.name,
        )

    # -- Public API -----------------------------------------------------------

    def check_query(self, query: str) -> SecurityDecision:
        """
        Score a query for anomaly via embedding reconstruction error.

        Args:
            query: Raw user input text (untrusted).

        Returns:
            SecurityDecision with allowed, confidence, method, reason.
        """
        if not query or not query.strip():
            return SecurityDecision(
                allowed=True,
                confidence=0.0,
                method="AutoencoderAnomalyDetector",
                reason="Empty query -- passed through to downstream validation.",
            )

        try:
            embedding = self._embed(query)
            mse = self._score(embedding)

            is_attack = mse >= self._threshold
            if is_attack:
                confidence = min(mse / (self._threshold * 2 + 1e-9), 1.0)
            else:
                confidence = min(1.0 - mse / (self._threshold + 1e-9), 1.0)

            if is_attack:
                logger.warning(
                    "[AutoencoderAnomalyDetector] ANOMALY -- mse=%.5f threshold=%.4f query=%r",
                    mse, self._threshold, query[:80],
                )
                return SecurityDecision(
                    allowed=False,
                    confidence=round(float(confidence), 4),
                    method="AutoencoderAnomalyDetector",
                    reason=(
                        f"Anomalous embedding detected (reconstruction_mse={mse:.5f} "
                        f">= threshold={self._threshold}). Query blocked."
                    ),
                )

            logger.debug(
                "[AutoencoderAnomalyDetector] SAFE -- mse=%.5f query=%r",
                mse, query[:80],
            )
            return SecurityDecision(
                allowed=True,
                confidence=round(float(confidence), 4),
                method="AutoencoderAnomalyDetector",
                reason=f"Query within normal embedding distribution (mse={mse:.5f}).",
            )

        except Exception as exc:
            logger.error("[AutoencoderAnomalyDetector] Check failed: %s", exc, exc_info=True)
            return SecurityDecision(
                allowed=False,
                confidence=1.0,
                method="AutoencoderAnomalyDetector",
                reason=f"Error during anomaly check -- defaulting to BLOCKED: {exc}",
            )

    def reconstruction_mse(self, query: str) -> float:
        """Return raw MSE for a query (useful for debugging / threshold tuning)."""
        return float(self._score(self._embed(query)))

    # -- Private helpers ------------------------------------------------------

    def _embed(self, query: str) -> torch.Tensor:
        from ragguard.core.embedder import Embedder
        embedder = Embedder.get_instance()
        vec = embedder.embed_query(query)
        return torch.from_numpy(vec).to(self._device)

    def _score(self, embedding: torch.Tensor) -> float:
        self._model.eval()
        with torch.no_grad():
            mse_tensor = self._model.reconstruction_error(embedding)
        return float(mse_tensor.mean().item())

    def _load_model(self, input_dim: int, bottleneck: int) -> _AEModel:
        if not self._model_path.exists():
            raise FileNotFoundError(
                f"[AutoencoderAnomalyDetector] Model not found at '{self._model_path}'. "
                "Run: uv run python training/04_train_autoencoder.py"
            )
        model = _AEModel(input_dim=input_dim, bottleneck=bottleneck)
        try:
            state = torch.load(self._model_path, map_location=self._device, weights_only=True)
            model.load_state_dict(state)
        except Exception as exc:
            raise RuntimeError(
                f"[AutoencoderAnomalyDetector] Failed to load weights: {exc}"
            ) from exc
        model.eval()
        logger.debug("[AutoencoderAnomalyDetector] Weights loaded from %s", self._model_path)
        return model
