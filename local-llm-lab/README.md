# local-llm-lab

A local-first toolkit for benchmarking Ollama LLM models and building a retrieval-augmented generation (RAG) study assistant. Everything runs offline when you use the `mock` backend.

## What's inside

| Part | Entry point | Purpose |
|------|-------------|---------|
| Benchmarker | `bench.py` | Run a set of prompts against multiple Ollama models, collect latency and response-quality metrics, write CSV + Markdown reports |
| Study assistant | `assistant.py` | Ingest `.txt`/`.md` documents, then answer questions using RAG (embed → retrieve → generate) |

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com/) running locally (only needed for real inference; `mock` mode works without it)
- `make` (optional, for convenience targets)

## Setup

```bash
# 1. Clone / navigate to this directory
cd local-llm-lab

# 2. Install runtime dependencies
pip install -r requirements.txt

# 3. (Optional) Install dev tools
pip install -r requirements-dev.txt

# 4. Copy the example env file and edit as needed
cp .env.example .env
```

## Add models

Copy `models.example.yaml` to `models.yaml` and list the Ollama model names you have pulled:

```yaml
models:
  - llama3.2
  - mistral
  - phi3
```

Pull a model with `ollama pull llama3.2` before running the benchmark.

## Run the benchmark

```bash
# Quick offline smoke-test (no Ollama needed)
python bench.py --backend mock

# Real Ollama run using models.yaml and the default prompt suite
make bench

# Custom options
python bench.py \
  --models models.yaml \
  --prompts prompts/benchmark_prompts.yaml \
  --backend ollama \
  --out-dir results/
```

Results are written to `results/benchmark.csv` and `results/benchmark.md`.

## Run the assistant

```bash
# Ingest a directory and ask a single question (offline)
python assistant.py --ingest docs/ --question "What is RAG?" --backend mock

# Interactive REPL backed by Ollama
make A

# Fully offline interactive mode
python assistant.py --ingest docs/ --backend mock --embedding-model mock
```

Type `quit` or `exit` (or press Ctrl+C) to leave the REPL.

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `LLM_BACKEND` | `ollama` | `ollama` or `mock` |
| `EMBEDDING_MODEL` | `mock` | `mock` or a sentence-transformers model name |
| `VECTOR_BACKEND` | `faiss` | `faiss` (only implemented option) |
| `PINECONE_API_KEY` | _(empty)_ | Pinecone API key (future use) |
| `PINECONE_INDEX` | `llmlab` | Pinecone index name (future use) |
| `TOP_K` | `3` | Number of chunks retrieved per question |
| `MODELS_CONFIG` | `models.yaml` | Path to model list YAML |
| `RESULTS_DIR` | `results` | Directory for benchmark output |

## Run tests

```bash
make test
# or
pytest tests/ -v
```

All tests are offline (MockClient + MockEmbedder + FaissStore). No Ollama or internet access required.

## Lint

```bash
make lint
# or
ruff check .
```

## Offline mode

Set `LLM_BACKEND=mock` and `EMBEDDING_MODEL=mock` in your `.env` (already the defaults in `.env.example`). The mock client returns deterministic responses based on the model name and prompt prefix — useful for testing the full pipeline without GPU or network access.

## Architecture

```
bench.py / assistant.py
       |
       v
llmlab/clients.py      LLMClient (abstract)
                         ├── OllamaClient  (HTTP → Ollama /api/generate)
                         └── MockClient    (deterministic, no network)

llmlab/embeddings.py   Embedder (abstract)
                         ├── MockEmbedder          (SHA-256 hash → unit vector)
                         └── SentenceTransformerEmbedder (optional dep)

llmlab/vector_store.py VectorStore (abstract)
                         ├── FaissStore   (IndexFlatIP, in-process)
                         └── PineconeStore (not yet implemented)

llmlab/rag.py           chunk_text / ingest_directory / answer_question
llmlab/benchmark.py     load_prompts / load_models / run_benchmark / results_to_*
llmlab/config.py        env-var constants
```

The abstract interfaces make it straightforward to swap in a different LLM provider, embedding model, or vector store without touching the pipeline code.
