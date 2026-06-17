# ml-foundations

A clean collection of runnable machine-learning exercises using scikit-learn, PyTorch, and Optuna. Each exercise is a self-contained Python script that prints metrics, saves plots, and accepts argparse arguments for key knobs.

## Exercises

| Folder | Description | How to run |
|---|---|---|
| `linear_regression/` | Ridge regression on California Housing; prints R2 / RMSE | `python exercises/linear_regression/train.py` |
| `logistic_regression/` | Logistic regression on Breast Cancer; prints accuracy / AUC, saves ROC curve | `python exercises/logistic_regression/train.py` |
| `clustering/` | K-Means + DBSCAN on blobs or Iris; prints silhouette scores | `python exercises/clustering/train.py` |
| `random_forest/` | Random-forest regression on California Housing; feature importances | `python exercises/random_forest/train.py` |
| `cnn_classifier/` | Small CNN for digit classification (sklearn Digits or MNIST) | `python exercises/cnn_classifier/train.py --fast` |
| `tuning/` | Optuna HPO over MLP on Digits; saves best params + CSV + plot | `python exercises/tuning/train.py --n-trials 20` |

## Setup

```bash
pip install -r requirements.txt
# For CNN and tuning exercises, also install PyTorch (CPU wheel):
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Quick start

```bash
# Run all standard exercises
make run-linear
make run-logistic
make run-clustering
make run-rf

# CNN (offline, uses sklearn Digits)
make run-cnn

# Hyperparameter search (10 trials for a quick demo)
make run-tuning
```

## Lint and test

```bash
make lint   # ruff check
make test   # pytest tests/
```

Tests run fully offline and do not require PyTorch (CNN and tuning tests are skipped when torch/optuna are absent).

## Results summary

| Exercise | Dataset | Key metric |
|---|---|---|
| Linear regression | California Housing | R2 ≈ 0.60, RMSE ≈ 0.73 |
| Logistic regression | Breast Cancer | Accuracy ≈ 0.97, AUC ≈ 0.996 |
| Clustering (blobs) | make\_blobs (k=4) | K-Means silhouette ≈ 0.79 |
| Random forest | California Housing | R2 ≈ 0.81, RMSE ≈ 0.51 |
| CNN (fast) | sklearn Digits | Test accuracy ≈ 0.97 after 3 epochs |
| Tuning | Digits (MLP) | Best val accuracy ≈ 0.97 in 30 trials |

## Project layout

```
ml-foundations/
├── exercises/          # One subdirectory per exercise
│   └── */
│       ├── train.py    # Runnable script
│       └── outputs/    # Generated plots and artefacts (gitignored is fine)
├── utils/              # Shared helpers: data loading, metrics, plotting, seeding
├── tests/              # Lightweight offline tests
├── requirements.txt
├── requirements-dev.txt
└── Makefile
```
