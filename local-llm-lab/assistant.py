"""
assistant.py — RAG-powered study assistant.

Usage examples
--------------
    # Ingest a docs folder, then ask a single question offline
    python assistant.py --ingest docs/ --question "What is RAG?" --backend mock

    # Interactive REPL mode (requires Ollama running)
    python assistant.py --ingest docs/

    # Interactive mode, offline
    python assistant.py --ingest docs/ --backend mock --embedding-model mock
"""

import argparse
import sys

from llmlab.clients import get_client
from llmlab.config import EMBEDDING_MODEL, TOP_K
from llmlab.embeddings import get_embedder
from llmlab.rag import answer_question, ingest_directory
from llmlab.vector_store import get_vector_store


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="RAG-powered study assistant backed by local LLMs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--ingest",
        metavar="DIR",
        default=None,
        help="Directory to ingest .txt and .md files from before querying.",
    )
    p.add_argument(
        "--question",
        metavar="TEXT",
        default=None,
        help="Single question (non-interactive mode). Exits after answering.",
    )
    p.add_argument(
        "--backend",
        choices=["ollama", "mock"],
        default=None,
        help="LLM backend to use (overrides LLM_BACKEND env var).",
    )
    p.add_argument(
        "--embedding-model",
        default=None,
        help=(
            f"Embedding model name (overrides EMBEDDING_MODEL env var, "
            f"currently {EMBEDDING_MODEL!r}). Use 'mock' for offline mode."
        ),
    )
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    # --- build pipeline components ---
    embedder = get_embedder(args.embedding_model)
    store = get_vector_store()
    client = get_client(args.backend)

    # --- optional ingest step ---
    if args.ingest:
        print(f"Ingesting documents from {args.ingest!r} …", flush=True)
        try:
            n_chunks = ingest_directory(args.ingest, embedder, store)
        except OSError as exc:
            print(f"Ingest failed: {exc}", file=sys.stderr)
            return 1
        print(f"Ingested {n_chunks} chunk(s).\n")

    # --- non-interactive single question ---
    if args.question:
        answer, chunks = answer_question(
            args.question, client, embedder, store, top_k=TOP_K
        )
        print(f"Q: {args.question}")
        print(f"A: {answer}")
        if chunks:
            print(f"\n[{len(chunks)} context chunk(s) retrieved]")
        return 0

    # --- interactive REPL ---
    print("Study Assistant ready. Type your question, or 'quit' / 'exit' to stop.\n")
    try:
        while True:
            try:
                question = input("Q: ").strip()
            except EOFError:
                # stdin closed (e.g. piped input finished)
                break

            if not question:
                continue
            if question.lower() in {"quit", "exit"}:
                print("Goodbye.")
                break

            answer, chunks = answer_question(
                question, client, embedder, store, top_k=TOP_K
            )
            print(f"A: {answer}")
            if chunks:
                print(f"   [{len(chunks)} context chunk(s) retrieved]")
            print()
    except KeyboardInterrupt:
        print("\nInterrupted. Goodbye.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
