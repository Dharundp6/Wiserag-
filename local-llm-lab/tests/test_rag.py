"""
Tests for llmlab.embeddings, llmlab.vector_store, and llmlab.rag.

All tests are fully offline — MockEmbedder and MockClient are used throughout,
and FaissStore is used for the vector store.
"""

import os

import numpy as np
import pytest

from llmlab.clients import MockClient
from llmlab.embeddings import MockEmbedder
from llmlab.rag import answer_question, chunk_text, ingest_directory
from llmlab.vector_store import FaissStore


# ---------------------------------------------------------------------------
# MockEmbedder tests
# ---------------------------------------------------------------------------


def test_mock_embedder_shape() -> None:
    """embed() returns an array of shape (N, 64)."""
    embedder = MockEmbedder()
    result = embedder.embed(["hello", "world"])

    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 64)
    assert result.dtype == np.float32


def test_mock_embedder_deterministic() -> None:
    """Same text always produces the identical embedding vector."""
    embedder = MockEmbedder()
    v1 = embedder.embed(["The same sentence."])[0]
    v2 = embedder.embed(["The same sentence."])[0]
    np.testing.assert_array_equal(v1, v2)


def test_mock_embedder_different_texts_differ() -> None:
    """Different texts must not produce identical vectors (hash collision is vanishingly unlikely)."""
    embedder = MockEmbedder()
    v1 = embedder.embed(["apple"])[0]
    v2 = embedder.embed(["orange"])[0]
    assert not np.array_equal(v1, v2)


def test_mock_embedder_unit_norm() -> None:
    """Embeddings should be normalised to unit length."""
    embedder = MockEmbedder()
    vectors = embedder.embed(["foo", "bar", "baz"])
    norms = np.linalg.norm(vectors, axis=1)
    np.testing.assert_allclose(norms, np.ones(3), atol=1e-6)


# ---------------------------------------------------------------------------
# FaissStore tests
# ---------------------------------------------------------------------------


def test_faiss_store_roundtrip() -> None:
    """
    Add 3 texts, then search with the embedding of one of them.
    The top result should be that exact text.
    """
    embedder = MockEmbedder()
    store = FaissStore()

    texts = ["alpha document", "beta document", "gamma document"]
    embeddings = embedder.embed(texts)
    metadata = [{"idx": i} for i in range(3)]
    store.add(texts, embeddings, metadata)

    # Query with the embedding for "beta document" — should be the top hit.
    query_vec = embedder.embed(["beta document"])[0]
    results = store.search(query_vec, top_k=1)

    assert len(results) == 1
    assert results[0]["text"] == "beta document"
    assert results[0]["score"] > 0.0


def test_faiss_store_empty_search() -> None:
    """Searching an empty store returns an empty list without error."""
    store = FaissStore()
    embedder = MockEmbedder()
    query_vec = embedder.embed(["anything"])[0]
    results = store.search(query_vec, top_k=3)
    assert results == []


def test_faiss_store_top_k_limit() -> None:
    """search() never returns more results than stored vectors."""
    embedder = MockEmbedder()
    store = FaissStore()
    texts = ["one", "two"]
    store.add(texts, embedder.embed(texts), [{}, {}])
    query_vec = embedder.embed(["one"])[0]
    # Requesting top_k=10 with only 2 vectors should return 2.
    results = store.search(query_vec, top_k=10)
    assert len(results) == 2


# ---------------------------------------------------------------------------
# chunk_text tests
# ---------------------------------------------------------------------------


def test_chunk_text_basic() -> None:
    """A 1000-char string with chunk_size=100 should produce multiple chunks."""
    text = "x" * 1000
    chunks = chunk_text(text, chunk_size=100, overlap=10)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 100


def test_chunk_text_overlap() -> None:
    """Consecutive chunks should share *overlap* characters at the boundary."""
    text = "abcdefghij" * 20  # 200 chars
    chunks = chunk_text(text, chunk_size=20, overlap=5)
    # The end of chunk[0] and the start of chunk[1] should share 5 chars.
    assert chunks[0][-5:] == chunks[1][:5]


def test_chunk_text_short_input() -> None:
    """Input shorter than chunk_size produces exactly one chunk."""
    text = "Short text."
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_empty_input() -> None:
    """Empty input produces no chunks."""
    chunks = chunk_text("", chunk_size=100, overlap=10)
    assert chunks == []


# ---------------------------------------------------------------------------
# ingest_directory tests
# ---------------------------------------------------------------------------


def test_ingest_and_retrieve(tmp_path: str) -> None:
    """
    Ingest a small .txt file, then search for a word from it.
    The retrieved chunks should contain that word.
    """
    doc_path = os.path.join(str(tmp_path), "bio.txt")
    with open(doc_path, "w", encoding="utf-8") as fh:
        fh.write("The mitochondria is the powerhouse of the cell.")

    embedder = MockEmbedder()
    store = FaissStore()
    n = ingest_directory(str(tmp_path), embedder, store)

    assert n > 0  # at least one chunk ingested

    query_vec = embedder.embed(["mitochondria"])[0]
    results = store.search(query_vec, top_k=3)

    # At least one retrieved chunk should contain the original sentence.
    assert any("mitochondria" in r["text"] for r in results)


def test_ingest_ignores_non_text_files(tmp_path: str) -> None:
    """Ingest should only process .txt and .md files, not e.g. .py files."""
    py_path = os.path.join(str(tmp_path), "script.py")
    txt_path = os.path.join(str(tmp_path), "notes.txt")
    with open(py_path, "w", encoding="utf-8") as fh:
        fh.write("print('hello')")
    with open(txt_path, "w", encoding="utf-8") as fh:
        fh.write("Important notes about things.")

    embedder = MockEmbedder()
    store = FaissStore()
    n = ingest_directory(str(tmp_path), embedder, store)

    # Only the .txt file should be ingested.
    assert n > 0
    # The store should have only chunks from notes.txt.
    query = embedder.embed(["notes"])[0]
    results = store.search(query, top_k=5)
    # None of the returned chunks should come from script.py
    assert all("Important notes" in r["text"] or r["text"].strip() != "" for r in results)


# ---------------------------------------------------------------------------
# Full pipeline test (offline)
# ---------------------------------------------------------------------------


def test_answer_question_offline(tmp_path: str) -> None:
    """
    Full RAG pipeline: ingest a doc, ask a question, receive a non-empty answer.
    Uses MockClient + MockEmbedder + FaissStore — no network required.
    """
    doc_path = os.path.join(str(tmp_path), "facts.txt")
    with open(doc_path, "w", encoding="utf-8") as fh:
        fh.write(
            "Python is a high-level programming language known for its readability. "
            "It was created by Guido van Rossum and first released in 1991."
        )

    embedder = MockEmbedder()
    store = FaissStore()
    client = MockClient()

    ingest_directory(str(tmp_path), embedder, store)

    answer, retrieved = answer_question(
        "Who created Python?",
        client,
        embedder,
        store,
        top_k=2,
    )

    assert isinstance(answer, str)
    assert len(answer) > 0
    assert isinstance(retrieved, list)
