"""Shared utilities for ml-foundations exercises."""

from utils.data import load_breast_cancer, load_california_housing, load_iris, make_blobs_dataset
from utils.metrics import print_classification_metrics, print_regression_metrics
from utils.plotting import save_figure
from utils.seed import set_seed

__all__ = [
    "load_california_housing",
    "load_breast_cancer",
    "load_iris",
    "make_blobs_dataset",
    "print_regression_metrics",
    "print_classification_metrics",
    "save_figure",
    "set_seed",
]
