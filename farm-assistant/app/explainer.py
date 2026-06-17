"""
Disease explainer module.

Two concrete implementations behind the ExplainerBase interface:
  - OllamaExplainer  — calls a locally hosted Ollama instance (real LLM).
  - CannedExplainer  — returns pre-written offline explanations keyed by disease.

Factory function get_explainer() returns the right one based on config.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod

import requests

from app.config import EXPLAINER, OLLAMA_HOST, OLLAMA_MODEL, OLLAMA_TIMEOUT

logger = logging.getLogger(__name__)


# ── Base interface ────────────────────────────────────────────────────────────


class ExplainerBase(ABC):
    """Abstract base for all explainer backends."""

    @abstractmethod
    def explain(self, disease: str) -> str:
        """
        Return a plain-language explanation of *disease* suitable for a
        non-technical farmer or home gardener.
        """


# ── Canned explainer ──────────────────────────────────────────────────────────

# Explanations cover the most common PlantVillage classes.  Keys are
# intentionally lowercase + stripped for fuzzy matching.
_CANNED: dict[str, str] = {
    "tomato___late_blight": (
        "Late blight is a serious fungal disease caused by Phytophthora infestans. "
        "It appears as dark, water-soaked spots on leaves that quickly turn brown and "
        "spread during cool, wet weather. Remove affected leaves immediately, avoid "
        "overhead watering, and apply a copper-based fungicide. Rotate tomato crops "
        "each season to prevent soil build-up."
    ),
    "tomato___early_blight": (
        "Early blight (Alternaria solani) shows up as dark brown spots with "
        "concentric rings — like a bullseye — on older lower leaves first. It thrives "
        "in warm, humid conditions. Remove infected leaves, water at the base of the "
        "plant, and apply a fungicide containing chlorothalonil or copper."
    ),
    "potato___early_blight": (
        "Early blight on potatoes is caused by the same fungus as tomato early blight "
        "(Alternaria solani). You'll see dark lesions with yellow halos on older leaves. "
        "Keep foliage dry, remove debris after harvest, and use certified disease-free "
        "seed potatoes next season."
    ),
    "potato___late_blight": (
        "Late blight on potatoes was responsible for the Irish potato famine. The "
        "disease spreads extremely fast in wet, cool conditions. Leaves show pale green "
        "water-soaked lesions that turn brown; white mould may appear on the underside. "
        "Destroy affected plants, do not compost them, and use resistant varieties."
    ),
    "corn_(maize)___northern_leaf_blight": (
        "Northern leaf blight (Exserohilum turcicum) produces long, cigar-shaped grey-"
        "green lesions on corn leaves. It spreads via wind-borne spores in moderate, "
        "humid weather. Plant resistant hybrids, rotate crops, and apply a fungicide "
        "at early sign of infection to protect the upper canopy and ear."
    ),
    "grape___black_rot": (
        "Black rot (Guignardia bidwellii) causes brown circular leaf spots with dark "
        "borders and eventually shrivels grapes into hard, black mummies. Prune out "
        "and dispose of all mummified fruit and dead canes in winter, and apply "
        "fungicide from bud-break through berry development."
    ),
    "apple___apple_scab": (
        "Apple scab (Venturia inaequalis) is one of the most common apple diseases "
        "worldwide. Look for olive-green to black velvety spots on leaves and fruit "
        "skin. Rake and destroy fallen leaves, improve air circulation by pruning, "
        "and apply a fungicide programme starting at green-tip in spring."
    ),
    "healthy": (
        "Great news — the leaf appears healthy! No signs of disease were detected. "
        "Keep up good horticultural practices: water at the base, ensure adequate "
        "spacing for airflow, and monitor regularly for early signs of trouble."
    ),
}

_DEFAULT_CANNED = (
    "This disease can damage your crop if left untreated. Remove and destroy "
    "affected plant material to slow the spread. Improve air circulation around "
    "plants, avoid overhead watering, and consult your local agricultural extension "
    "office for the most appropriate fungicide or treatment for your region."
)


def _normalise_key(disease: str) -> str:
    return disease.strip().lower()


class CannedExplainer(ExplainerBase):
    """Offline explainer using pre-written responses. No network required."""

    def explain(self, disease: str) -> str:
        key = _normalise_key(disease)

        # Exact match first
        if key in _CANNED:
            return _CANNED[key]

        # Partial match — useful for model label variants
        for canned_key, text in _CANNED.items():
            if canned_key in key or key in canned_key:
                return text

        logger.info("No canned explanation for '%s' — using default.", disease)
        return _DEFAULT_CANNED


# ── Ollama explainer ──────────────────────────────────────────────────────────

_SYSTEM_PROMPT = (
    "You are an agricultural assistant helping small-scale farmers understand "
    "plant diseases. Explain diseases in simple, practical language — no jargon. "
    "Always include: what the disease is, how it spreads, and 2-3 actionable "
    "treatment or prevention steps. Keep the response under 150 words."
)


class OllamaExplainer(ExplainerBase):
    """
    Calls a locally hosted Ollama instance to generate explanations.
    Falls back to CannedExplainer if Ollama is unreachable.
    """

    def __init__(self) -> None:
        self._fallback = CannedExplainer()
        self._base_url = OLLAMA_HOST.rstrip("/")
        self._model = OLLAMA_MODEL

    def _call_ollama(self, prompt: str) -> str:
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
        }
        response = requests.post(
            f"{self._base_url}/api/chat",
            json=payload,
            timeout=OLLAMA_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
        # Ollama chat response: {"message": {"content": "..."}}
        return data["message"]["content"].strip()

    def explain(self, disease: str) -> str:
        prompt = (
            f"A plant leaf scan detected the following condition: {disease!r}. "
            "Please explain what this means and what the farmer should do."
        )
        try:
            text = self._call_ollama(prompt)
            logger.info("Ollama explanation received for '%s'", disease)
            return text
        except (requests.RequestException, KeyError, json.JSONDecodeError) as exc:
            logger.warning(
                "Ollama unreachable or returned unexpected response (%s). "
                "Falling back to canned explainer.",
                exc,
            )
            return self._fallback.explain(disease)


# ── Factory ───────────────────────────────────────────────────────────────────


def get_explainer() -> ExplainerBase:
    """
    Return the appropriate explainer based on the EXPLAINER env var.
      - "ollama"  → OllamaExplainer (with automatic canned fallback)
      - "canned"  → CannedExplainer (fully offline)
    """
    if EXPLAINER == "canned":
        logger.info("Using CannedExplainer (EXPLAINER=canned)")
        return CannedExplainer()
    logger.info("Using OllamaExplainer (model: %s at %s)", OLLAMA_MODEL, OLLAMA_HOST)
    return OllamaExplainer()
