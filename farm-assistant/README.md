# Farm Assistant

A full-stack tool for plant disease detection from leaf images, with plain-language explanations for non-technical users.

Upload a leaf photo → get a disease label → get a farmer-friendly explanation of what to do.

---

## Architecture

```
static/          HTML/CSS/JS upload UI (served by FastAPI)
app/
  config.py      Reads all env vars in one place
  detector.py    YOLO loader + stub fallback
  explainer.py   ExplainerBase interface, OllamaExplainer, CannedExplainer
  main.py        FastAPI app: /detect, /explain, /analyze, /health
tests/           pytest suite — runs fully offline
```

### Detection backends

| Mode | Env | Behaviour |
|------|-----|-----------|
| **Stub** (default) | `DETECTOR=stub` | Returns a clearly-labelled sample prediction. No ML deps. Safe for development. |
| **YOLO** | `DETECTOR=yolo` + `YOLO_WEIGHTS=/path/to/model.pt` | Loads real Ultralytics YOLO weights and runs inference. Automatically falls back to stub if the weights file is missing or `ultralytics` is not installed. |

### Explanation backends

| Mode | Env | Behaviour |
|------|-----|-----------|
| **Ollama** (default) | `EXPLAINER=ollama` | Calls `qwen2.5:7b` (or the model in `OLLAMA_MODEL`) running locally. Falls back to canned responses automatically if Ollama is unreachable. |
| **Canned** | `EXPLAINER=canned` | Offline pre-written responses keyed by disease name. No network required. |

---

## Quick start

### 1. Install Python deps

```bash
pip install -r requirements-dev.txt   # includes test/lint tools
```

### 2. (Optional) Set up Ollama for real explanations

Install Ollama from https://ollama.ai, then pull the model:

```bash
ollama pull qwen2.5:7b
ollama serve          # starts the API on http://localhost:11434
```

### 3. (Optional) Set up YOLO for real detection

Install ultralytics (large download — includes PyTorch):

```bash
pip install ultralytics
```

Then point `YOLO_WEIGHTS` at a `.pt` file trained on a plant disease dataset such as PlantVillage.

### 4. Configure environment

```bash
cp .env.example .env
# Edit .env to taste — defaults work out of the box without Ollama or YOLO
```

### 5. Run the server

```bash
make run
# or directly:
uvicorn app.main:app --reload --port 8002
```

Open http://localhost:8002 in your browser.

---

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Upload UI |
| `GET` | `/health` | Liveness probe — returns `{"status":"ok"}` |
| `POST` | `/detect` | Multipart image → detection result |
| `POST` | `/explain` | `{"disease": "…"}` → explanation |
| `POST` | `/analyze` | Multipart image → detect + explain in one call |

### Example curl

```bash
# Detect only
curl -X POST http://localhost:8002/detect \
  -F "image=@/path/to/leaf.jpg"

# Explain a known disease
curl -X POST http://localhost:8002/explain \
  -H "Content-Type: application/json" \
  -d '{"disease": "Tomato___Late_blight"}'

# Full analysis in one call
curl -X POST http://localhost:8002/analyze \
  -F "image=@/path/to/leaf.jpg"
```

---

## Tests

```bash
make test
# or:
pytest tests/ -v
```

Tests run fully offline using the stub detector and canned explainer. No YOLO weights, no Ollama, no network required.

---

## Lint

```bash
make lint
# or:
ruff check .
```

---

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DETECTOR` | `stub` | `stub` or `yolo` |
| `YOLO_WEIGHTS` | *(empty)* | Path to YOLO `.pt` file |
| `EXPLAINER` | `ollama` | `ollama` or `canned` |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `qwen2.5:7b` | Model tag to use with Ollama |
| `OLLAMA_TIMEOUT` | `30` | Seconds to wait for Ollama |
| `APP_HOST` | `0.0.0.0` | Uvicorn bind host |
| `APP_PORT` | `8002` | Uvicorn bind port |

---

## Stub / fallback behaviour

The application is designed to degrade gracefully at every step:

- No `YOLO_WEIGHTS` → stub detector returns a labelled sample prediction with `confidence: 0.0` and `source: "stub"`.
- Ollama unreachable → `OllamaExplainer` catches the network error and delegates to `CannedExplainer`.
- Set `DETECTOR=stub` and `EXPLAINER=canned` for a fully self-contained demo with zero heavy dependencies.
