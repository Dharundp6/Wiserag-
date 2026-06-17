.PHONY: lint test run-linear run-logistic run-clustering run-rf run-cnn run-tuning

lint:
	ruff check .

test:
	pytest tests/ -v

run-linear:
	python exercises/linear_regression/train.py

run-logistic:
	python exercises/logistic_regression/train.py

run-clustering:
	python exercises/clustering/train.py

run-rf:
	python exercises/random_forest/train.py

run-cnn:
	python exercises/cnn_classifier/train.py --fast

run-tuning:
	python exercises/tuning/train.py --n-trials 10
