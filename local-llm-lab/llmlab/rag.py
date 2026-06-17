"""
Retrieval-Augmented Generation (RAG) pipeline utilities.

Provides:
  chunk_text        — split long text into overlapping character-based windows
  ingest_directory  — walk a directory, chunk files, embed, store
  answer_question   — embed question, retrieve context, generate answer
"""

import os

from llmlab.clients import LLMClient
from llmlab.embeddings import Embedder
from llmlab.vector_store import VectorStore


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Split *text* into overlapping character-based windows.

    Parameters
    ----------
    text:
        Input text to split.
    chunk_size:
        Maximum characters per chunk.
    overlap:
        Number of characters to repeat at the start of the next chunk.
        Must be less than *chunk_size*.

    Returns
    -------
    list[str]
        Non-empty chunks. The last chunk may be shorter than *chunk_size*.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(f"overlap must be in [0, chunk_size), got {overlap}")

    step = chunk_size - overlap
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunk = text[start : start + chunk_size]
        if chunk.strip():  # skip whitespace-only windows
            chunks.append(chunk)
        start += step
    return chunks


def ingest_directory(
    directory: str,
    embedder: Embedder,
    store: VectorStore,
) -> int:
    """
    Walk *directory*, read ``.txt`` and ``.md`` files, chunk, embed, and add
    to *store*.

    Parameters
    ----------
    directory:
        Root directory to walk recursively.
    embedder:
        Embedder instance to produce chunk vectors.
    store:
        VectorStore to receive the chunks.

    Returns
    -------
    int
        Total number of chunks ingested across all files.
    """
    total_chunks = 0
    for root, _dirs, files in os.walk(directory):
        for fname in files:
            if not (fname.endswith(".txt") or fname.endswith(".md")):
                continue
            fpath = os.path.join(root, fname)
            try:
                with open(fpath, encoding="utf-8") as fh:
                    text = fh.read()
            except OSError:
                # Skip files that can't be read (permissions, binary, etc.)
                continue

            chunks = chunk_text(text)
            if not chunks:
                continue

            embeddings = embedder.embed(chunks)
            metadata = [{"source": fpath, "chunk_index": i} for i in range(len(chunks))]
            store.add(chunks, embeddings, metadata)
            total_chunks += len(chunks)

    return total_chunks


def answer_question(
    question: str,
    client: LLMClient,
    embedder: Embedder,
    store: VectorStore,
    top_k: int = 3,
) -> tuple[str, list[str]]:
    """
    Full RAG pipeline: embed question → retrieve chunks → generate answer.

    Parameters
    ----------
    question:
        User's question string.
    client:
        LLMClient to use for generation.
    embedder:
        Must be the same embedder used during ingest (same vector space).
    store:
        VectorStore that has been populated via :func:`ingest_directory`.
    top_k:
        Number of context chunks to retrieve.

    Returns
    -------
    tuple[str, list[str]]
        ``(answer_text, retrieved_chunks)`` where *retrieved_chunks* are the
        raw text strings provided as context to the LLM.
    """
    # Embed the question into the same space as the stored chunks.
    query_vec = embedder.embed([question])[0]

    hits = store.search(query_vec, top_k=top_k)
    retrieved_chunks = [h["text"] for h in hits]

    # Build a simple RAG prompt.
    context_block = "\n\n".join(retrieved_chunks) if retrieved_chunks else "(no context)"
    prompt = (
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

    # Use the first model name the client knows; for Ollama, the caller
    # supplies it via the model arg.  We use a sensible default here.
    answer, _latency = client.generate(prompt, model="default")
    return answer, retrieved_chunks
