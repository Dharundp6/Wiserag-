"""Integration-style tests for Retriever using MockEmbedder + FaissVectorStore."""

from __future__ import annotations

from app.embeddings import MockEmbedder
from app.retriever import Retriever

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SAMPLE_DOCS = [
    {
        "text": "The quick brown fox jumps over the lazy dog. " * 5,
        "source": "doc_a",
        "metadata": {"author": "tester"},
    },
    {
        "text": "Python is a popular programming language for data science. " * 5,
        "source": "doc_b",
        "metadata": {"author": "tester"},
    },
    {
        "text": "FastAPI makes it easy to build REST APIs with Python. " * 5,
        "source": "doc_c",
        "metadata": {},
    },
]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestIngest:
    """Tests for Retriever.ingest."""

    def test_ingest_returns_chunk_count(self, retriever: Retriever) -> None:
        """ingest returns a positive integer equal to chunks stored."""
        count = retriever.ingest(SAMPLE_DOCS)
        assert isinstance(count, int)
        assert count > 0

    def test_ingest_updates_store_count(self, retriever: Retriever) -> None:
        """After ingest, vector_store.count() matches returned chunk count."""
        count = retriever.ingest(SAMPLE_DOCS)
        assert retriever._store.count() == count

    def test_ingest_empty_list(self, retriever: Retriever) -> None:
        """Ingesting an empty list stores nothing and returns 0."""
        count = retriever.ingest([])
        assert count == 0
        assert retriever._store.count() == 0

    def test_ingest_multiple_batches(self, retriever: Retriever) -> None:
        """Ingesting in two batches accumulates chunks."""
        count1 = retriever.ingest(SAMPLE_DOCS[:1])
        count2 = retriever.ingest(SAMPLE_DOCS[1:])
        assert retriever._store.count() == count1 + count2


class TestSearch:
    """Tests for Retriever.search."""

    def test_search_empty_store_returns_empty(self, retriever: Retriever) -> None:
        """Searching an empty store returns an empty list."""
        results = retriever.search("anything", top_k=5)
        assert results == []

    def test_search_returns_results(self, retriever: Retriever) -> None:
        """After ingest, search returns non-empty results."""
        retriever.ingest(SAMPLE_DOCS)
        results = retriever.search("Python programming", top_k=3)
        assert len(results) > 0

    def test_search_result_structure(self, retriever: Retriever) -> None:
        """Each search result has the expected keys with correct types."""
        retriever.ingest(SAMPLE_DOCS)
        results = retriever.search("fox", top_k=2)
        for r in results:
            assert "text" in r
            assert "source" in r
            assert "score" in r
            assert "metadata" in r
            assert isinstance(r["text"], str)
            assert isinstance(r["score"], float)

    def test_search_top_k_respected(self, retriever: Retriever) -> None:
        """search never returns more than top_k results."""
        retriever.ingest(SAMPLE_DOCS)
        for k in (1, 2, 5):
            results = retriever.search("test", top_k=k)
            assert len(results) <= k

    def test_search_scores_descending(self, retriever: Retriever) -> None:
        """Results are ordered by score descending."""
        retriever.ingest(SAMPLE_DOCS)
        results = retriever.search("API", top_k=5)
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_mock_embedder_determinism(self) -> None:
        """MockEmbedder produces the same vector for the same text."""
        emb = MockEmbedder()
        v1 = emb.embed(["hello world"])
        v2 = emb.embed(["hello world"])
        import numpy as np

        assert np.allclose(v1, v2)
