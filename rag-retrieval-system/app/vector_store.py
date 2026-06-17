"""Vector store backends for storing and retrieving embeddings."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.config import Settings


class VectorStore(ABC):
    """Abstract base class for vector stores."""

    @abstractmethod
    def add(self, embeddings: np.ndarray, metadata: list[dict]) -> None:
        """Add embeddings and their associated metadata.

        Args:
            embeddings: 2-D float32 array of shape (n, dim).
            metadata: List of n metadata dicts, one per embedding.
        """

    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int) -> list[dict]:
        """Search for the nearest neighbours of a query embedding.

        Args:
            query_embedding: 1-D float32 array of shape (dim,).
            top_k: Number of results to return.

        Returns:
            List of dicts with keys "score" (float) and "metadata" (dict),
            sorted by score descending.
        """

    @abstractmethod
    def count(self) -> int:
        """Return the total number of vectors stored."""


class FaissVectorStore(VectorStore):
    """In-memory vector store backed by FAISS IndexFlatIP.

    Uses inner-product similarity, which equals cosine similarity when
    vectors are L2-normalised before insertion and querying.
    """

    def __init__(self, dim: int) -> None:
        """Initialise a FAISS flat inner-product index.

        Args:
            dim: Dimensionality of the embedding vectors.

        Raises:
            ImportError: If faiss-cpu is not installed.
        """
        try:
            import faiss  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "faiss-cpu is required. Install it with: pip install faiss-cpu"
            ) from exc

        self._index = faiss.IndexFlatIP(dim)
        self._metadata: list[dict] = []

    def add(self, embeddings: np.ndarray, metadata: list[dict]) -> None:
        """Add L2-normalised embeddings to the index.

        Args:
            embeddings: Float32 array of shape (n, dim).  Vectors are
                normalised in-place before insertion.
            metadata: List of n metadata dicts.
        """
        import faiss  # type: ignore[import]

        vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
        faiss.normalize_L2(vecs)
        self._index.add(vecs)
        self._metadata.extend(metadata)

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[dict]:
        """Search the index for the top-k nearest neighbours.

        Args:
            query_embedding: 1-D or 2-D float32 array.
            top_k: Number of results to return.

        Returns:
            List of {"score": float, "metadata": dict} sorted by score desc.
        """
        import faiss  # type: ignore[import]

        if self._index.ntotal == 0:
            return []

        vec = np.ascontiguousarray(
            query_embedding.reshape(1, -1), dtype=np.float32
        )
        faiss.normalize_L2(vec)
        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(vec, k)

        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append({"score": float(score), "metadata": self._metadata[idx]})

        results.sort(key=lambda r: r["score"], reverse=True)
        return results

    def count(self) -> int:
        """Return the number of indexed vectors."""
        return int(self._index.ntotal)


class PineconeVectorStore(VectorStore):
    """Vector store backed by Pinecone (stub implementation)."""

    def __init__(self, index_name: str, api_key: str, environment: str) -> None:
        """Connect to a Pinecone index.

        Args:
            index_name: Name of the Pinecone index.
            api_key: Pinecone API key.
            environment: Pinecone environment string.

        Raises:
            ImportError: If pinecone-client is not installed.
        """
        try:
            import pinecone  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "pinecone-client is required for the Pinecone backend. "
                "Install it with: pip install pinecone-client"
            ) from exc

        pinecone.init(api_key=api_key, environment=environment)
        self._index = pinecone.Index(index_name)
        self._index_name = index_name

    def add(self, embeddings: np.ndarray, metadata: list[dict]) -> None:
        """Upsert embeddings into Pinecone.

        Args:
            embeddings: Float32 array of shape (n, dim).
            metadata: List of n metadata dicts.
        """
        vectors = []
        for i, (vec, meta) in enumerate(zip(embeddings.tolist(), metadata)):
            doc_id = meta.get("source", "doc") + f"_{i}"
            vectors.append({"id": doc_id, "values": vec, "metadata": meta})
        self._index.upsert(vectors=vectors)

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[dict]:
        """Query Pinecone for the top-k nearest neighbours.

        Args:
            query_embedding: 1-D float32 array.
            top_k: Number of results to return.

        Returns:
            List of {"score": float, "metadata": dict} sorted by score desc.
        """
        response = self._index.query(
            vector=query_embedding.tolist(), top_k=top_k, include_metadata=True
        )
        results = []
        for match in response.get("matches", []):
            results.append({"score": float(match["score"]), "metadata": match.get("metadata", {})})
        return results

    def count(self) -> int:
        """Return the approximate total vector count from Pinecone stats."""
        stats = self._index.describe_index_stats()
        return int(stats.get("total_vector_count", 0))


def get_vector_store(config: Settings) -> VectorStore:
    """Factory that returns a VectorStore based on configuration.

    Args:
        config: Application settings.

    Returns:
        A VectorStore instance (Faiss or Pinecone).
    """
    if config.VECTOR_BACKEND == "pinecone":
        return PineconeVectorStore(
            index_name=config.PINECONE_INDEX,
            api_key=config.PINECONE_API_KEY,
            environment=config.PINECONE_ENVIRONMENT,
        )
    # Default to FAISS; dim determined by embedder at startup
    return FaissVectorStore(dim=384)
