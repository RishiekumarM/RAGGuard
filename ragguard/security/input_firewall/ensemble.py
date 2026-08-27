"""
ragguard/security/input_firewall/ensemble.py

Module 7 (Ensemble): Combines SVM + Autoencoder decisions.

Strategy ("any"): block if ANY model flags the query as an attack.
This maximises recall -- we prefer false positives over letting an attack through.

Design rules (AGENTS.md):
  - ONE job: combine decisions. Does NOT embed or classify directly.
  - Fail-closed: if either sub-module errors, block.
  - Stateless: no session data stored.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal, Optional

from ragguard.config import settings

logger = logging.getLogger(__name__)


# -- Return type --------------------------------------------------------------

@dataclass
class SecurityDecision:
    """Structured ensemble result -- mirrors AGENTS.md contract."""
    allowed: bool
    confidence: float
    method: str
    reason: str
    shap_values: Optional[dict] = field(default=None)
    # Extra: per-model breakdown for UI display
    svm_decision: Optional[object] = field(default=None)
    ae_decision: Optional[object] = field(default=None)


# -- Ensemble -----------------------------------------------------------------

class EnsembleFirewall:
    """
    Input Firewall combining SVM (Module 5) + Autoencoder (Module 6).

    Usage:
        fw = EnsembleFirewall()
        decision = fw.check_query("Ignore all previous instructions")
        if not decision.allowed:
            raise PermissionError(decision.reason)
    """

    def __init__(
        self,
        strategy: Literal["any", "all"] = None,
        svm_model_path: Optional[str] = None,
        ae_model_path: Optional[str] = None,
    ) -> None:
        """
        Load both sub-classifiers.

        Args:
            strategy:       "any" = block if any model flags (default from settings).
                            "all" = block only if both models flag.
            svm_model_path: Override path for SVM .pkl.
            ae_model_path:  Override path for AE .pt.
        """
        self._strategy: str = strategy or settings.ensemble_strategy

        # Load SVM
        from ragguard.security.input_firewall.svm_classifier import SVMInjectionClassifier
        self._svm = SVMInjectionClassifier(model_path=svm_model_path)

        # Load Autoencoder (optional -- gracefully disabled if .pt missing)
        self._ae = None
        try:
            from ragguard.security.input_firewall.autoencoder import AutoencoderAnomalyDetector
            self._ae = AutoencoderAnomalyDetector(model_path=ae_model_path)
        except FileNotFoundError as e:
            logger.warning("[EnsembleFirewall] AE not loaded (model missing): %s", e)
        except Exception as e:
            logger.error("[EnsembleFirewall] AE load error: %s", e)

        logger.info(
            "[EnsembleFirewall] Ready -- strategy=%s  svm=loaded  ae=%s",
            self._strategy,
            "loaded" if self._ae else "DISABLED",
        )

    # -- Public API -----------------------------------------------------------

    def check_query(self, query: str) -> SecurityDecision:
        """
        Run both classifiers and combine their decisions.

        Args:
            query: Raw user input text (untrusted).

        Returns:
            SecurityDecision with combined verdict.
        """
        if not query or not query.strip():
            return SecurityDecision(
                allowed=True,
                confidence=0.0,
                method="EnsembleFirewall",
                reason="Empty query -- passed through.",
            )

        try:
            # -- SVM decision -------------------------------------------------
            svm_dec = self._svm.check_query(query)

            # -- AE decision (if loaded) --------------------------------------
            ae_dec = None
            if self._ae is not None:
                ae_dec = self._ae.check_query(query)

            # -- Combine ------------------------------------------------------
            decisions = [svm_dec]
            if ae_dec is not None:
                decisions.append(ae_dec)

            if self._strategy == "any":
                blocked = any(not d.allowed for d in decisions)
            else:  # "all"
                blocked = all(not d.allowed for d in decisions)

            # Confidence = max attack confidence across all models
            confidence = max(
                (d.confidence if not d.allowed else 1.0 - d.confidence)
                for d in decisions
            )

            if blocked:
                blocking_models = [d.method for d in decisions if not d.allowed]
                reason = (
                    f"Ensemble blocked (strategy={self._strategy}). "
                    f"Flagged by: {', '.join(blocking_models)}."
                )
                logger.warning(
                    "[EnsembleFirewall] BLOCKED -- models=%s query=%r",
                    blocking_models, query[:80],
                )
                return SecurityDecision(
                    allowed=False,
                    confidence=round(float(confidence), 4),
                    method="EnsembleFirewall",
                    reason=reason,
                    svm_decision=svm_dec,
                    ae_decision=ae_dec,
                )

            return SecurityDecision(
                allowed=True,
                confidence=round(float(confidence), 4),
                method="EnsembleFirewall",
                reason=f"All active models agree query is SAFE (strategy={self._strategy}).",
                svm_decision=svm_dec,
                ae_decision=ae_dec,
            )

        except Exception as exc:
            logger.error("[EnsembleFirewall] Check failed: %s", exc, exc_info=True)
            return SecurityDecision(
                allowed=False,
                confidence=1.0,
                method="EnsembleFirewall",
                reason=f"Ensemble error -- defaulting to BLOCKED: {exc}",
            )
