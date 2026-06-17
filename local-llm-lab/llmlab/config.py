"""
Configuration loaded from environment variables with sensible defaults.

Copy .env.example to .env and source it (or use python-dotenv in your entry
point) before importing this module.
"""

import os

# ---------------------------------------------------------------------------
# LLM backend
# ---------------------------------------------------------------------------
OLLAMA_HOST: str = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
LLM_BACKEND: str = os.environ.get("LLM_BACKEND", "ollama")

# ---------------------------------------------------------------------------
# Embedding / vector store
# ---------------------------------------------------------------------------
EMBEDDING_MODEL: str = os.environ.get("EMBEDDING_MODEL", "mock")
VECTOR_BACKEND: str = os.environ.get("VECTOR_BACKEND", "faiss")

# ---------------------------------------------------------------------------
# Pinecone (optional)
# ---------------------------------------------------------------------------
PINECONE_API_KEY: str = os.environ.get("PINECONE_API_KEY", "")
PINECONE_INDEX: str = os.environ.get("PINECONE_INDEX", "llmlab")

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
TOP_K: int = int(os.environ.get("TOP_K", "3"))

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODELS_CONFIG: str = os.environ.get("MODELS_CONFIG", "models.yaml")
RESULTS_DIR: str = os.environ.get("RESULTS_DIR", "results")
