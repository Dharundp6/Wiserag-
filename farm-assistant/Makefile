.PHONY: run test lint install install-dev

# Start the development server with auto-reload
run:
	uvicorn app.main:app --reload --port 8002

# Run the full test suite (offline — no network required)
test:
	pytest tests/ -v

# Lint with ruff (check only, no auto-fix)
lint:
	ruff check .

# Install runtime dependencies
install:
	pip install -r requirements.txt

# Install dev + test dependencies
install-dev:
	pip install -r requirements-dev.txt
