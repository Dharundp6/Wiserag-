# Implementation Prompt — Portfolio Monorepo

Paste everything below into your coding agent. Fill in the two git placeholders first.

---

You are setting up and implementing a portfolio **monorepo** that contains several self-contained projects. Build each project so it is runnable, documented, and clean. Work methodically: scaffold the structure first, then implement project by project, committing as you go.

## Critical: Git attribution rules (do this before the first commit)

- Set the git author for this repo to me, and use it for every commit:
  - `git config user.name "Dharun Prasanth S"`
  - `git config user.email "dharunjagan009@gmail.com"`
- **Do NOT add yourself (Claude / the assistant) as a contributor or co-author in any form.**
- **Do NOT include** a `Co-Authored-By: Claude ...` trailer in any commit message.
- **Do NOT include** lines like `🤖 Generated with Claude Code`, `Generated with ...`, or any tool-attribution footer in commit messages, the README, or code comments.
- Write commit messages as if I authored them: concise, conventional-commit style (e.g. `feat: add FAISS retriever`, `docs: write root README`), no attribution metadata of any kind.
- If any global git config would inject a co-author trailer, override it locally so commits stay clean.

## Global requirements

- One repository, projects isolated in top-level folders.
- Each project must have: its own `README.md`, dependency file (`requirements.txt` or `pyproject.toml`), a `.env.example` listing required keys, and a `make run` / documented run command.
- Root `README.md` with an overview table linking to each project, plus a tech-stack summary.
- A root `.gitignore` (Python, Node, models, `.env`, `__pycache__`, `node_modules`, large weights).
- Use environment variables for all secrets and external services (Gemini API key, Pinecone key/index, Ollama host). Never hardcode keys.
- For anything that needs heavyweight external resources (trained YOLO weights, local LLMs via Ollama, paid APIs): implement the full code path, document how to supply the resource, and add a lightweight mock/stub fallback so the app still starts and tests pass without it. Do not fabricate trained weights or fake results.
- Add minimal but real tests where it makes sense (unit tests for retrieval, parsing, classification utils). Add a root CI workflow (`.github/workflows/ci.yml`) running lint + tests.
- Keep code typed and reasonably commented; prefer clarity over cleverness.

## Repository structure

```
portfolio/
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

## Project 1 — rag-retrieval-system

A production-style document retrieval API.

- **Stack:** Python, FastAPI, sentence-transformers (embeddings), FAISS (local) with an optional Pinecone backend toggled by env var.
- **Features:** ingest documents from multiple sources (local files + a pluggable connector interface), chunk + embed, store vectors, expose `/search` and `/ingest` endpoints, return ranked results with scores.
- **Retrieval:** embedding-based dense retrieval with vector search; include a simple re-ranking/scoring step and configurable top-k.
- **Deliverables:** FastAPI app, retriever module, ingestion script, `.env.example` (`PINECONE_API_KEY`, `PINECONE_INDEX`, `EMBEDDING_MODEL`), tests for chunking + retrieval, README with curl examples.

## Project 2 — farm-assistant

Full-stack farm assistant web app (plant disease detection + natural-language explanations).

- **Stack:** Python backend (FastAPI or Flask), simple web front-end (React or plain HTML/JS).
- **Vision:** YOLO-based plant-disease detection on uploaded leaf images. Provide a `model/` loader that uses real weights if present, else a stub detector returning a documented sample prediction.
- **Explanations:** integrate a locally hosted **Qwen 2.5 7B via Ollama** to turn a detected disease into a plain-language explanation for non-technical users; abstract the LLM call behind an interface with an offline canned-response fallback.
- **Deliverables:** upload UI, detection endpoint, explanation endpoint, `.env.example` (`OLLAMA_HOST`, `OLLAMA_MODEL`), README with setup for Ollama + weights.

## Project 3 — skillscan

Full-stack resume analyzer + generator + chatbot.

- **Stack:** Flask, HTML/CSS/JS, scikit-learn, Google Gemini, LaTeX.
- **Resume Analyzer:** accept PDF / DOCX / TXT uploads, extract text, predict job roles using TF-IDF + KNN + OneVsRestClassifier (include a small training script + sample dataset), and produce personalised feedback via Gemini (interface with offline fallback).
- **Resume Generator:** collect input via a form, convert to LaTeX via Gemini, compile to a downloadable PDF (use a LaTeX toolchain; document the dependency).
- **Chatbot:** Gemini-powered assistant that is aware of the analyzer's feedback context.
- **Deliverables:** Flask app, model training/inference modules, LaTeX templates, `.env.example` (`GEMINI_API_KEY`), README, tests for the parsing + classification utils.

## Project 4 — ml-foundations

A clean, notebook-and-script collection of ML exercises.

- **Stack:** Python, scikit-learn, Optuna, matplotlib.
- **Contents:** linear regression (housing prices), logistic regression (binary classification), a small CNN classifier (PyTorch or Keras), K-means + DBSCAN clustering, random-forest regression. Each as a runnable script with a short README explaining the dataset, approach, and result.
- **Tuning:** one example using **Optuna** for automated hyperparameter search on a deep-learning model, with the study results saved.
- **Deliverables:** organized `exercises/` folder, shared utils, requirements, README index.

## Project 5 — local-llm-lab

Local LLM benchmarking + a RAG study assistant.

- **Stack:** Python, Ollama / LM Studio integration, FAISS + Pinecone option.
- **Benchmarking:** a script that runs the same prompts across multiple local models (configurable list) and records latency + basic quality notes into a results table.
- **Study assistant:** a small RAG app that ingests local documents and answers context-aware questions (reuse patterns from Project 1 where sensible; keep it independent).
- **Deliverables:** benchmark runner, RAG assistant CLI/app, `.env.example`, README.

## Project 6 — csharp-blazor-basics

- **Stack:** C#, Blazor.
- **Contents:** a minimal Blazor app with a couple of small dynamic components demonstrating data binding and events.
- **Deliverables:** runnable project, README with `dotnet run` instructions.

## Working method

1. Scaffold the full tree, root README, `.gitignore`, and CI; set the git author config; make the first clean commit.
2. Implement each project in its own series of small, conventional commits.
3. Ensure every project starts and its tests pass (with stubs/fallbacks where external resources are absent).
4. Finish with a pass over the root README so it accurately reflects what was built.
5. Re-check: no commit contains any co-author or tool-attribution trailer.
