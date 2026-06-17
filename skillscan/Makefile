.PHONY: run test lint train

run:
	flask --app app run --port 8003 --debug

test:
	pytest tests/ -v

lint:
	ruff check .

train:
	python train.py
