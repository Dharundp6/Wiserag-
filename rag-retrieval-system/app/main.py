"""FastAPI application entry point."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.config import Settings, settings
from app.connectors import LocalFileConnector
from app.embeddings import get_embedder
from app.retriever import Retriever
from app.vector_store import get_vector_store

# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class DocumentModel(BaseModel):
    """A single document for ingestion."""

    text: str
    source: str = ""
    metadata: dict[str, Any] = {}


class IngestRequest(BaseModel):
    """Request body for the /ingest endpoint."""

    documents: list[DocumentModel] = []
    paths: list[str] = []


class IngestResponse(BaseModel):
    """Response body for the /ingest endpoint."""

    chunks_ingested: int


class SearchRequest(BaseModel):
    """Request body for the /search endpoint."""

    query: str
    top_k: int = 5


class SearchResult(BaseModel):
    """A single search result."""

    text: str
    source: str
    score: float
    metadata: dict[str, Any]


class SearchResponse(BaseModel):
    """Response body for the /search endpoint."""

    results: list[SearchResult]
    total: int


class HealthResponse(BaseModel):
    """Response body for the /health endpoint."""

    status: str
    chunks_indexed: int


# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------


class AppState:
    """Holds shared application components."""

    retriever: Retriever


_state = AppState()


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):  # type: ignore[type-arg]
    """Initialise embedder, vector store, and retriever on startup."""
    cfg: Settings = settings
    embedder = get_embedder(cfg.EMBEDDING_MODEL)
    vector_store = get_vector_store(cfg)
    _state.retriever = Retriever(embedder=embedder, vector_store=vector_store, config=cfg)
    yield
    # Shutdown: nothing to clean up for FAISS in-memory store.


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="RAG Retrieval System", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health and the number of indexed chunks."""
    return HealthResponse(
        status="ok",
        chunks_indexed=_state.retriever._store.count(),
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(body: IngestRequest) -> IngestResponse:
    """Ingest documents into the vector store.

    Accepts inline documents and/or file paths.
    """
    documents: list[dict] = [doc.model_dump() for doc in body.documents]

    if body.paths:
        try:
            connector = LocalFileConnector(body.paths)
            documents.extend(connector.load())
        except OSError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not documents:
        raise HTTPException(status_code=400, detail="No documents or paths provided.")

    try:
        count = _state.retriever.ingest(documents)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    return IngestResponse(chunks_ingested=count)


@app.post("/search", response_model=SearchResponse)
def search(body: SearchRequest) -> SearchResponse:
    """Search the vector store for chunks relevant to a query."""
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    try:
        results = _state.retriever.search(body.query, top_k=body.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Search failed: {exc}") from exc

    return SearchResponse(
        results=[SearchResult(**r) for r in results],
        total=len(results),
    )
