"""
Vector store abstractions.

Backends
--------
FaissStore    — in-process FAISS index (IndexFlatIP); good for local dev
PineconeStore — skeleton placeholder; raises NotImplementedError until implemented

Use ``get_vector_store()`` as the factory; it respects the VECTOR_BACKEND env var.
"""

from abc import ABC, abstractmethod

import numpy as np

from llmlab.config import VECTOR_BACKEND


class VectorStore(ABC):
    """Abstract base for all vector store backends."""

    @abstractmethod
    def add(
        self,
        texts: list[str],
        embeddings: np.ndarray,
        metadata: list[dict],
    ) -> None:
        """
        Add texts and their pre-computed embeddings to the store.

        Parameters
        ----------
        texts:
            Raw text strings (parallel to *embeddings*).
        embeddings:
            Float32 array of shape ``(len(texts), dim)``.
        metadata:
            Arbitrary per-chunk metadata dicts (parallel to *texts*).
        """

    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int) -> list[dict]:
        """
        Retrieve the *top_k* most similar entries.

        Parameters
        ----------
        query_embedding:
            1-D float32 array of the same dimension as stored embeddings.
        top_k:
            Number of results to return.

        Returns
        -------
        list[dict]
            Each dict has keys ``text``, ``metadata``, and ``score``
            (inner-product similarity, higher is better).
        """


class FaissStore(VectorStore):
    """
    In-process vector store built on FAISS ``IndexFlatIP`` (inner product).

    When embeddings are unit-normalised (as MockEmbedder and most
    SentenceTransformer models produce), inner product equals cosine similarity.

    Texts and metadata are kept in parallel Python lists alongside the index.
    """

    def __init__(self) -> None:
        # Defer index creation until the first add() call so we know the dim.
        self._index = None  # faiss.IndexFlatIP, created lazily
        self._texts: list[str] = []
        self._metadata: list[dict] = []

    def add(
        self,
        texts: list[str],
        embeddings: np.ndarray,
        metadata: list[dict],
    ) -> None:
        import faiss  # type: ignore[import]

        embeddings = embeddings.astype(np.float32)

        if self._index is None:
            dim = embeddings.shape[1]
            self._index = faiss.IndexFlatIP(dim)

        self._index.add(embeddings)
        self._texts.extend(texts)
        self._metadata.extend(metadata)

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[dict]:
        if self._index is None or self._index.ntotal == 0:
            return []

        # FAISS expects a 2-D array: (n_queries, dim)
        q = query_embedding.astype(np.float32).reshape(1, -1)
        # Clamp top_k to the number of stored vectors to avoid FAISS assertion.
        effective_k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(q, effective_k)

        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                # FAISS fills unused slots with -1 when fewer vectors than k exist.
                continue
            results.append(
                {
                    "text": self._texts[idx],
                    "metadata": self._metadata[idx],
                    "score": float(score),
                }
            )
        return results


class PineconeStore(VectorStore):
    """
    Pinecone vector store — not yet implemented.

    # TODO: implement using pinecone-client>=3.0.0
    #   1. Create a Pinecone client with PINECONE_API_KEY.
    #   2. Connect to / create the index named PINECONE_INDEX.
    #   3. Implement add() via index.upsert() with generated UUIDs.
    #   4. Implement search() via index.query().
    """

    def __init__(self) -> None:
        raise NotImplementedError(
            "Pinecone support is not yet implemented. "
            "Set VECTOR_BACKEND=faiss (the default) to use the local FAISS store. "
            "To add Pinecone support: install pinecone-client and implement this class."
        )

    def add(self, texts: list[str], embeddings: np.ndarray, metadata: list[dict]) -> None:  # pragma: no cover
        raise NotImplementedError

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[dict]:  # pragma: no cover
        raise NotImplementedError


def get_vector_store(backend: str | None = None) -> VectorStore:
    """
    Factory that returns a VectorStore.

    Parameters
    ----------
    backend:
        ``"faiss"`` (or None / omitted) → FaissStore.
        ``"pinecone"`` → PineconeStore (raises NotImplementedError until implemented).
        Falls back to the ``VECTOR_BACKEND`` environment variable when None.
    """
    resolved = backend if backend is not None else VECTOR_BACKEND
    if resolved == "pinecone":
        return PineconeStore()
    return FaissStore()
