"""
Text embedding abstractions.

Supports:
  MockEmbedder              — deterministic hash-based embeddings, no ML deps
  SentenceTransformerEmbedder — wraps sentence-transformers (optional dep)

Use ``get_embedder()`` as the factory; it respects the EMBEDDING_MODEL env var.
"""

import hashlib
from abc import ABC, abstractmethod

import numpy as np

from llmlab.config import EMBEDDING_MODEL

# Dimensionality used by MockEmbedder. Keep small to keep tests fast.
_MOCK_DIM = 64


class Embedder(ABC):
    """Abstract base for all embedding backends."""

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """
        Embed a list of strings.

        Parameters
        ----------
        texts:
            Input strings to embed.

        Returns
        -------
        np.ndarray
            Float32 array of shape ``(len(texts), dim)``.
        """


class MockEmbedder(Embedder):
    """
    Deterministic embedder that uses SHA-256 to produce fixed-dim vectors.

    Same text always yields the same unit-length float32 vector.
    No ML library required.

    Algorithm
    ---------
    1. SHA-256 digest of UTF-8 encoded text → 32 bytes.
    2. Repeat those bytes enough times to fill ``_MOCK_DIM`` float32 values.
    3. View as float32 and slice to exactly ``_MOCK_DIM`` elements.
    4. Normalise to unit L2 length (safe: hash output is never all-zeros).
    """

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.stack([self._embed_one(t) for t in texts], axis=0)
        return vectors

    @staticmethod
    def _embed_one(text: str) -> np.ndarray:
        digest = hashlib.sha256(text.encode("utf-8")).digest()  # 32 bytes

        # We need _MOCK_DIM float32 values (= _MOCK_DIM * 4 bytes).
        # Tile the 32-byte digest enough times then trim.
        needed_bytes = _MOCK_DIM * 4
        repeated = (digest * ((needed_bytes // len(digest)) + 1))[:needed_bytes]

        vec = np.frombuffer(repeated, dtype=np.float32).copy()  # shape (64,)

        # Normalise to unit length so inner-product == cosine similarity.
        norm = np.linalg.norm(vec)
        vec /= norm
        return vec


class SentenceTransformerEmbedder(Embedder):
    """
    Embedder backed by the ``sentence-transformers`` library.

    The import is deferred so that the rest of the package works even when
    sentence-transformers is not installed.
    """

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Run: pip install sentence-transformers  "
                "or set EMBEDDING_MODEL=mock to use the offline mock embedder."
            ) from exc
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        # encode() returns a numpy array by default.
        vectors = self._model.encode(texts, convert_to_numpy=True)
        return vectors.astype(np.float32)


def get_embedder(model_name: str | None = None) -> Embedder:
    """
    Factory that returns an Embedder.

    Uses *model_name* if given; otherwise falls back to the ``EMBEDDING_MODEL``
    environment variable.  The value ``"mock"`` selects :class:`MockEmbedder`;
    any other value is passed to :class:`SentenceTransformerEmbedder`.
    """
    resolved = model_name if model_name is not None else EMBEDDING_MODEL
    if resolved == "mock":
        return MockEmbedder()
    return SentenceTransformerEmbedder(resolved)
