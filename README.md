# Portfolio Monorepo

A collection of self-contained projects spanning retrieval-augmented generation, computer vision, classical machine learning, local LLM tooling, and web development. Each project lives in its own top-level folder, is independently runnable, and ships with its own README, dependencies, and `.env.example`.

## Projects

| Project | Folder | Stack | What it does |
| --- | --- | --- | --- |
| RAG Retrieval System | [`rag-retrieval-system/`](./rag-retrieval-system) | FastAPI · sentence-transformers · FAISS / Pinecone | Document ingestion + dense retrieval API with re-ranking and configurable top-k. |
| Farm Assistant | [`farm-assistant/`](./farm-assistant) | FastAPI · YOLO · Ollama (Qwen 2.5 7B) · HTML/JS | Plant-disease detection on leaf images with plain-language LLM explanations. |
| SkillScan | [`skillscan/`](./skillscan) | Flask · scikit-learn · Gemini · LaTeX | Resume analyzer (role prediction), LaTeX resume generator, and context-aware chatbot. |
| ML Foundations | [`ml-foundations/`](./ml-foundations) | scikit-learn · PyTorch · Optuna · matplotlib | Runnable ML exercises: regression, classification, clustering, CNN, and Optuna tuning. |
| Local LLM Lab | [`local-llm-lab/`](./local-llm-lab) | Ollama · FAISS / Pinecone | Local-model benchmarking harness and a RAG study assistant. |
| C# Blazor Basics | [`csharp-blazor-basics/`](./csharp-blazor-basics) | C# · Blazor | Minimal Blazor app demonstrating data binding and events. |

## Tech stack summary

- **Languages:** Python, C#, JavaScript
- **Web / API:** FastAPI, Flask, Blazor
- **ML / DL:** scikit-learn, PyTorch, Optuna, sentence-transformers, YOLO (Ultralytics)
- **LLMs:** Google Gemini, local models via Ollama (Qwen 2.5 7B)
- **Vector search:** FAISS (local), Pinecone (optional)
- **Tooling:** pytest, ruff, GitHub Actions CI

## Conventions

Every project follows the same shape:

- `README.md` — overview, setup, and run command
- `requirements.txt` / `pyproject.toml` — dependencies
- `.env.example` — required environment variables (copy to `.env`)
- A documented `make run` or equivalent run command

All secrets (API keys, hosts, index names) are supplied via environment variables — nothing is hardcoded. Projects that depend on heavyweight external resources (trained YOLO weights, local LLMs, paid APIs) implement the full code path and ship a lightweight mock/stub fallback so the app still starts and tests pass without the resource.

## Repository layout

```
.
├── README.md
├── .gitignore
├── .github/workflows/ci.yml
├── rag-retrieval-system/
├── farm-assistant/
├── skillscan/
├── ml-foundations/
├── local-llm-lab/
└── csharp-blazor-basics/
```

## Continuous integration

The root [CI workflow](./.github/workflows/ci.yml) runs lint (`ruff`) and the test suites (`pytest`) for every Python project on each push and pull request.
