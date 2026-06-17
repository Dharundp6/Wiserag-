.PHONY: bench assistant test lint

bench:
	python bench.py

assistant:
	python assistant.py --ingest docs/

test:
	pytest tests/ -v

lint:
	ruff check .
