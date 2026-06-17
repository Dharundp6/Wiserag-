"""Tests for the chunk_text function."""

from __future__ import annotations

from app.chunking import chunk_text


class TestChunkText:
    """Unit tests for chunk_text."""

    def test_basic_split(self) -> None:
        """Text longer than chunk_size is split into multiple chunks."""
        words = list(range(30))
        text = " ".join(str(w) for w in words)
        chunks = chunk_text(text, chunk_size=10, overlap=2)
        assert len(chunks) > 1

    def test_each_chunk_word_count(self) -> None:
        """All chunks except possibly the last have <= chunk_size words."""
        text = " ".join(str(i) for i in range(100))
        chunk_size = 15
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=3)
        for chunk in chunks[:-1]:
            assert len(chunk.split()) <= chunk_size

    def test_overlap(self) -> None:
        """Consecutive chunks share 'overlap' words at the boundary."""
        text = " ".join(str(i) for i in range(50))
        chunk_size = 10
        overlap = 3
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        assert len(chunks) >= 2

        words_0 = chunks[0].split()
        words_1 = chunks[1].split()
        # Last 'overlap' words of chunk 0 == first 'overlap' words of chunk 1
        assert words_0[-overlap:] == words_1[:overlap]

    def test_empty_string(self) -> None:
        """Empty string returns an empty list."""
        assert chunk_text("", chunk_size=10, overlap=2) == []

    def test_whitespace_only(self) -> None:
        """Whitespace-only string returns an empty list."""
        assert chunk_text("   \n\t  ", chunk_size=10, overlap=2) == []

    def test_shorter_than_chunk_size(self) -> None:
        """Text shorter than chunk_size is returned as a single chunk."""
        text = "hello world"
        chunks = chunk_text(text, chunk_size=100, overlap=10)
        assert chunks == ["hello world"]

    def test_exact_chunk_size(self) -> None:
        """Text exactly chunk_size words is returned as a single chunk."""
        text = " ".join(["word"] * 10)
        chunks = chunk_text(text, chunk_size=10, overlap=2)
        assert len(chunks) == 1
        assert len(chunks[0].split()) == 10

    def test_params_respected(self) -> None:
        """Different chunk_size/overlap produce proportionally different results."""
        text = " ".join(str(i) for i in range(100))
        chunks_large = chunk_text(text, chunk_size=20, overlap=5)
        chunks_small = chunk_text(text, chunk_size=10, overlap=2)
        # Smaller chunk_size → more chunks
        assert len(chunks_small) > len(chunks_large)
