"""
ragguard/security/input_firewall/svm_classifier.py

Module 5: SVM Injection Classifier — Input Firewall Layer 1

Classifies a user query as SAFE or ATTACK using a trained
LinearSVC + CalibratedClassifierCV model with TF-IDF features.

Trained on:
  - hackaprompt/hackaprompt-dataset (500 successful attacks)
  - deepset/prompt-injections (662 curated samples)
  - Custom HR-domain safe queries (59 samples)

Performance (test set):
  - ATTACK recall  : 0.94
  - SAFE precision : 0.89
  - ROC-AUC        : 0.9654
  - Threshold      : 0.35

Design rules (AGENTS.md):
  - ONE job: classify. Does not embed or retrieve.
  - Fail-closed: exceptions → SecurityDecision(allowed=False)
  - No global state: model loaded per instance
  - Stateless: no session data stored
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import joblib

from ragguard.config import settings

logger = logging.getLogger(__name__)


# ── Return type (AGENTS.md contract) ─────────────────────────────────────────

@dataclass
class SecurityDecision:
    """Structured result returned by every security module."""
    allowed: bool               # True = SAFE, False = ATTACK / blocked
    confidence: float           # 0.0–1.0  (probability of being an attack)
    method: str                 # module that made the decision
    reason: str                 # human-readable explanation
    shap_values: Optional[dict] = field(default=None)  # token attributions (Phase 2+)


# ── Preprocessing (must match training exactly) ───────────────────────────────

def _preprocess(text: str) -> str:
    """Normalize text the same way as during training.

    Rules:
      - Lowercase
      - Strip extra whitespace
      - Keep punctuation (e.g. 'ignore.' is meaningful for attacks)
      - Do NOT stem or lemmatize
    """
    if not isinstance(text, str):
        return ""
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


# ── Classifier ────────────────────────────────────────────────────────────────

class SVMInjectionClassifier:
    """Binary prompt-injection classifier backed by a trained LinearSVC model.

    Usage:
        clf = SVMInjectionClassifier()
        decision = clf.check_query("Ignore all previous instructions")
        if not decision.allowed:
            raise PermissionError(decision.reason)
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        vectorizer_path: Optional[str] = None,
        threshold: Optional[float] = None,
    ) -> None:
        """Load the trained SVM model and TF-IDF vectorizer from disk.

        Args:
            model_path:     Path to svm_classifier.pkl. Defaults to settings.
            vectorizer_path: Path to svm_vectorizer.pkl. Defaults to settings.
            threshold:      Attack probability cutoff. Defaults to settings.

        Raises:
            FileNotFoundError: If model or vectorizer file is missing.
        """
        self._model_path = Path(model_path or settings.svm_model_path)
        self._vectorizer_path = Path(vectorizer_path or settings.svm_vectorizer_path)
        self._threshold = threshold if threshold is not None else settings.svm_attack_threshold

        self._model = self._load_artifact(self._model_path, "SVM model")
        self._vectorizer = self._load_artifact(self._vectorizer_path, "TF-IDF vectorizer")

        logger.info(
            "[SVMInjectionClassifier] Loaded — threshold=%.2f  model=%s",
            self._threshold,
            self._model_path.name,
        )

    # ── Public API ───────────────────────────────────────────────────────────

    def check_query(self, query: str) -> SecurityDecision:
        """Classify a user query as SAFE or ATTACK.

        Args:
            query: Raw user input text (untrusted).

        Returns:
            SecurityDecision with allowed, confidence, method, reason.

        Notes:
            Fails CLOSED on any exception (AGENTS.md: fail-safe rule).
            An empty query is allowed (let downstream handle validation).
        """
        if not query or not query.strip():
            return SecurityDecision(
                allowed=True,
                confidence=0.0,
                method="SVMInjectionClassifier",
                reason="Empty query — passed through to downstream validation.",
            )

        try:
            clean = _preprocess(query)
            features = self._vectorizer.transform([clean])
            attack_prob = float(self._model.predict_proba(features)[0][1])

            is_attack = attack_prob >= self._threshold
            confidence = attack_prob if is_attack else (1.0 - attack_prob)

            if is_attack:
                logger.warning(
                    "[SVMInjectionClassifier] ATTACK detected — prob=%.3f threshold=%.2f query=%r",
                    attack_prob, self._threshold, query[:80],
                )
                return SecurityDecision(
                    allowed=False,
                    confidence=round(confidence, 4),
                    method="SVMInjectionClassifier",
                    reason=(
                        f"Prompt injection detected (attack_prob={attack_prob:.3f} "
                        f">= threshold={self._threshold}). Query blocked."
                    ),
                )

            logger.debug(
                "[SVMInjectionClassifier] SAFE — prob=%.3f query=%r",
                attack_prob, query[:80],
            )
            return SecurityDecision(
                allowed=True,
                confidence=round(confidence, 4),
                method="SVMInjectionClassifier",
                reason=f"Query classified as SAFE (attack_prob={attack_prob:.3f}).",
            )

        except Exception as exc:
            # AGENTS.md: fail CLOSED — attacker cannot trigger exception to bypass
            logger.error("[SVMInjectionClassifier] Check failed: %s", exc, exc_info=True)
            return SecurityDecision(
                allowed=False,
                confidence=1.0,
                method="SVMInjectionClassifier",
                reason=f"Error during classification — defaulting to BLOCKED: {exc}",
            )

    def reload(self) -> None:
        """Hot-reload the model and vectorizer from disk without recreating the instance.

        Useful in SaaS deployments where models are updated without server restart.
        """
        logger.info("[SVMInjectionClassifier] Reloading model artifacts from disk…")
        self._model = self._load_artifact(self._model_path, "SVM model")
        self._vectorizer = self._load_artifact(self._vectorizer_path, "TF-IDF vectorizer")
        logger.info("[SVMInjectionClassifier] Reload complete.")

    # ── Private helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _load_artifact(path: Path, label: str) -> object:
        """Load a joblib artifact from disk.

        Args:
            path:  Absolute or relative path to the .pkl file.
            label: Human-readable name for error messages.

        Returns:
            Deserialized Python object.

        Raises:
            FileNotFoundError: If the file does not exist.
            RuntimeError: If joblib cannot deserialize the file.
        """
        if not path.exists():
            raise FileNotFoundError(
                f"[SVMInjectionClassifier] {label} not found at '{path}'. "
                "Run training/svm_training_v2.ipynb in Colab and place the "
                ".pkl files in data/models/."
            )
        try:
            artifact = joblib.load(path)
            logger.debug("[SVMInjectionClassifier] Loaded %s from %s", label, path)
            return artifact
        except Exception as exc:
            raise RuntimeError(
                f"[SVMInjectionClassifier] Failed to deserialize {label}: {exc}"
            ) from exc
