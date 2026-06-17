"""Embedding backends for converting text to dense vectors."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod

import numpy as np


class BaseEmbedder(ABC):
    """Abstract base class for text embedders."""

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts into dense vectors.

        Args:
            texts: List of strings to embed.

        Returns:
            A 2-D float32 array of shape (len(texts), dim).
        """


class MockEmbedder(BaseEmbedder):
    """Deterministic hashing-based embedder for testing.

    Produces 384-dimensional unit-length float32 vectors without
    any external dependencies or randomness.
    """

    DIM: int = 384

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts using SHA-256 hashing (deterministic, no randomness).

        Args:
            texts: List of strings to embed.

        Returns:
            Array of shape (len(texts), 384) with unit-norm float32 rows.
        """
        vectors: list[np.ndarray] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            # digest is 32 bytes; repeat to fill 384 floats
            raw = np.frombuffer(digest * ((self.DIM // len(digest)) + 1), dtype=np.uint8)
            raw = raw[: self.DIM].astype(np.float32)
            # shift to [-1, 1]
            raw = raw / 127.5 - 1.0
            norm = np.linalg.norm(raw)
            if norm > 0:
                raw = raw / norm
            vectors.append(raw)
        return np.stack(vectors, axis=0)


class SentenceTransformerEmbedder(BaseEmbedder):
    """Embedder backed by sentence-transformers library."""

    def __init__(self, model_name: str) -> None:
        """Load a SentenceTransformer model.

        Args:
            model_name: HuggingFace model name or local path.

        Raises:
            ImportError: If sentence-transformers is not installed.
            RuntimeError: If the model cannot be loaded.
        """
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required. Install it with: "
                "pip install sentence-transformers"
            ) from exc

        try:
            self._model = SentenceTransformer(model_name)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load SentenceTransformer model '{model_name}': {exc}"
            ) from exc

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts using the loaded SentenceTransformer model.

        Args:
            texts: List of strings to embed.

        Returns:
            L2-normalized float32 array of shape (len(texts), dim).
        """
        embeddings: np.ndarray = self._model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        )
        return embeddings.astype(np.float32)


def get_embedder(model_name: str) -> BaseEmbedder:
    """Factory that returns an appropriate embedder.

    Args:
        model_name: "mock" returns MockEmbedder; anything else returns
            SentenceTransformerEmbedder(model_name).

    Returns:
        A BaseEmbedder instance.
    """
    if model_name == "mock":
        return MockEmbedder()
    return SentenceTransformerEmbedder(model_name)
