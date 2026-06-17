# RAG Retrieval System

A production-style Retrieval-Augmented Generation (RAG) backend built with FastAPI, FAISS, and sentence-transformers. Supports pluggable vector backends (FAISS or Pinecone), overlapping text chunking, and a re-ranking step on retrieval.

## Features

- Overlapping word-count-based chunking
- Sentence-transformer embeddings (or a fast mock embedder for testing)
- FAISS flat inner-product index for cosine similarity search
- Optional Pinecone backend
- Length-penalty re-ranking on retrieved chunks
- REST API with `/health`, `/ingest`, and `/search` endpoints
- File ingestion from local `.txt` / `.md` files

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env with your settings
```

### 3. Run the server

```bash
make run
# or: uvicorn app.main:app --reload --port 8001
```

## Environment Variables

| Variable              | Default              | Description                              |
|-----------------------|----------------------|------------------------------------------|
| `VECTOR_BACKEND`      | `faiss`              | Vector backend: `faiss` or `pinecone`    |
| `PINECONE_API_KEY`    | *(empty)*            | Pinecone API key (Pinecone backend only) |
| `PINECONE_INDEX`      | *(empty)*            | Pinecone index name                      |
| `PINECONE_ENVIRONMENT`| *(empty)*            | Pinecone environment                     |
| `EMBEDDING_MODEL`     | `all-MiniLM-L6-v2`  | Sentence-transformer model name or `mock`|
| `CHUNK_SIZE`          | `512`                | Words per chunk                          |
| `CHUNK_OVERLAP`       | `64`                 | Overlapping words between chunks         |
| `TOP_K`               | `5`                  | Default number of results to return      |

## API Examples

### Health check

```bash
curl http://localhost:8001/health
```

```json
{"status": "ok", "chunks_indexed": 42}
```

### Ingest inline text

```bash
curl -X POST http://localhost:8001/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {"text": "FastAPI is a modern web framework.", "source": "intro", "metadata": {}}
    ]
  }'
```

```json
{"chunks_ingested": 1}
```

### Ingest from files

```bash
curl -X POST http://localhost:8001/ingest \
  -H "Content-Type: application/json" \
  -d '{"paths": ["/path/to/document.txt"]}'
```

### Search

```bash
curl -X POST http://localhost:8001/search \
  -H "Content-Type: application/json" \
  -d '{"query": "web framework", "top_k": 3}'
```

```json
{
  "results": [
    {
      "text": "FastAPI is a modern web framework.",
      "source": "intro",
      "score": 0.91,
      "metadata": {"source": "intro", "chunk_index": 0}
    }
  ],
  "total": 1
}
```

### Ingest via CLI script

```bash
python scripts/ingest.py --paths /path/to/file.txt
python scripts/ingest.py --texts "Some inline text to index"
```

## Running Tests

```bash
make test
# or: pytest tests/ -v
```

Tests use `MockEmbedder` and `FaissVectorStore` — no network or model downloads needed.

## Linting

```bash
make lint
# or: ruff check .
```
