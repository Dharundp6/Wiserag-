"""Shared pytest fixtures for the test suite."""

from __future__ import annotations

import pytest

from app.config import Settings
from app.embeddings import MockEmbedder
from app.retriever import Retriever
from app.vector_store import FaissVectorStore


@pytest.fixture()
def embedder() -> MockEmbedder:
    """Return a deterministic mock embedder."""
    return MockEmbedder()


@pytest.fixture()
def vector_store() -> FaissVectorStore:
    """Return a fresh FAISS vector store with dim=384."""
    return FaissVectorStore(dim=384)


@pytest.fixture()
def config() -> Settings:
    """Return default settings for testing."""
    return Settings(
        VECTOR_BACKEND="faiss",
        EMBEDDING_MODEL="mock",
        CHUNK_SIZE=10,
        CHUNK_OVERLAP=2,
        TOP_K=5,
    )


@pytest.fixture()
def retriever(embedder: MockEmbedder, vector_store: FaissVectorStore, config: Settings) -> Retriever:
    """Return a Retriever wired with mock embedder and FAISS store."""
    return Retriever(embedder=embedder, vector_store=vector_store, config=config)
