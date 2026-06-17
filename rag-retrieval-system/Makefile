.PHONY: run test lint

run:
	uvicorn app.main:app --reload --port 8001

test:
	pytest tests/ -v

lint:
	ruff check .
