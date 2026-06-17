"""
LLM client abstractions.

Supports two backends:
  - OllamaClient  — talks to a locally running Ollama server
  - MockClient    — returns deterministic fake responses; useful for tests and
                    offline development without Ollama installed
"""

import time
from abc import ABC, abstractmethod

import requests

from llmlab.config import LLM_BACKEND, OLLAMA_HOST


class LLMClient(ABC):
    """Abstract base for all LLM backends."""

    @abstractmethod
    def generate(self, prompt: str, model: str) -> tuple[str, float]:
        """
        Generate a response for *prompt* using *model*.

        Returns
        -------
        tuple[str, float]
            (response_text, latency_seconds)
        """


class OllamaClient(LLMClient):
    """Client that calls a locally running Ollama server."""

    def __init__(self, host: str | None = None) -> None:
        self._host = host or OLLAMA_HOST
        self._endpoint = f"{self._host}/api/generate"

    def generate(self, prompt: str, model: str) -> tuple[str, float]:
        payload = {"model": model, "prompt": prompt, "stream": False}
        t0 = time.monotonic()
        try:
            resp = requests.post(self._endpoint, json=payload, timeout=120)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Ollama request failed (host={self._host!r}, model={model!r}): {exc}"
            ) from exc
        latency = time.monotonic() - t0
        data = resp.json()
        return data["response"], latency


class MockClient(LLMClient):
    """
    Deterministic fake LLM client for offline use and testing.

    The response is derived purely from the model name and the first 40
    characters of the prompt, so the same inputs always produce the same
    output — no randomness, no network required.
    """

    # Fixed sleep keeps test timing predictable without random import.
    _LATENCY_S = 0.1

    def generate(self, prompt: str, model: str) -> tuple[str, float]:
        snippet = prompt[:40]
        response = f"Mock response for model={model!r}: {snippet!r}..."
        time.sleep(self._LATENCY_S)
        return response, self._LATENCY_S


def get_client(backend: str | None = None) -> LLMClient:
    """
    Factory that returns an LLMClient based on *backend* or the
    ``LLM_BACKEND`` environment variable.

    Parameters
    ----------
    backend:
        ``"mock"`` → MockClient, anything else (or None) → OllamaClient.
        When None, falls back to the ``LLM_BACKEND`` env var.
    """
    resolved = backend if backend is not None else LLM_BACKEND
    if resolved == "mock":
        return MockClient()
    return OllamaClient()
