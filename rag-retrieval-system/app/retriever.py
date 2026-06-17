"""Retriever: orchestrates ingestion and search over the vector store."""

from __future__ import annotations

from app.chunking import chunk_text
from app.config import Settings
from app.embeddings import BaseEmbedder
from app.vector_store import VectorStore


class Retriever:
    """Combines an embedder and a vector store to support ingest and search."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        vector_store: VectorStore,
        config: Settings,
    ) -> None:
        """Initialise the retriever.

        Args:
            embedder: Embedder used to convert text to vectors.
            vector_store: Backend for storing and querying vectors.
            config: Application settings (chunk size, overlap, top_k, etc.).
        """
        self._embedder = embedder
        self._store = vector_store
        self._config = config

    def ingest(self, documents: list[dict]) -> int:
        """Chunk, embed, and store a list of documents.

        Each document dict must have keys: "text" (str), "source" (str),
        "metadata" (dict).

        Args:
            documents: List of document dicts to ingest.

        Returns:
            Total number of chunks stored.
        """
        all_chunks: list[str] = []
        all_metadata: list[dict] = []

        for doc in documents:
            text: str = doc.get("text", "")
            source: str = doc.get("source", "")
            original_metadata: dict = doc.get("metadata", {})

            chunks = chunk_text(text, self._config.CHUNK_SIZE, self._config.CHUNK_OVERLAP)
            for idx, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_metadata.append(
                    {
                        "text": chunk,
                        "source": source,
                        "chunk_index": idx,
                        **original_metadata,
                    }
                )

        if not all_chunks:
            return 0

        embeddings = self._embedder.embed(all_chunks)
        self._store.add(embeddings, all_metadata)
        return len(all_chunks)

    def search(self, query: str, top_k: int) -> list[dict]:
        """Embed a query and retrieve the top-k most relevant chunks.

        Applies a length-penalty re-ranking on top of cosine score:
            final_score = cosine_score * (1.0 - 0.1 * min(1.0, word_count / 500))

        This slightly penalises very long chunks.

        Args:
            query: The search query string.
            top_k: Maximum number of results to return.

        Returns:
            List of result dicts with keys: text, source, score, metadata.
            Sorted by final_score descending.
        """
        query_vec = self._embedder.embed([query])[0]
        raw_results = self._store.search(query_vec, top_k=top_k * 2)

        reranked: list[dict] = []
        for result in raw_results:
            meta = result["metadata"]
            chunk_text_str: str = meta.get("text", "")
            cosine_score: float = result["score"]
            word_count = len(chunk_text_str.split())
            length_penalty = 0.1 * min(1.0, word_count / 500)
            final_score = cosine_score * (1.0 - length_penalty)

            reranked.append(
                {
                    "text": chunk_text_str,
                    "source": meta.get("source", ""),
                    "score": final_score,
                    "metadata": meta,
                }
            )

        reranked.sort(key=lambda r: r["score"], reverse=True)
        return reranked[:top_k]
