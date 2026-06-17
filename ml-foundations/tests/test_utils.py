"""Tests for utils package — all offline, no torch required."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.data import (
    load_breast_cancer,
    load_california_housing,
    load_iris,
    make_blobs_dataset,
)
from utils.metrics import print_classification_metrics, print_regression_metrics
from utils.seed import set_seed


def test_set_seed_does_not_raise():
    set_seed(0)
    set_seed(123)


def test_load_california_housing_shape():
    X, y = load_california_housing()
    assert X.shape[1] == 8
    assert len(X) == len(y)
    assert len(X) > 100


def test_load_breast_cancer_shape():
    X, y = load_breast_cancer()
    assert X.shape[1] == 30
    assert set(y.unique()) == {0, 1}


def test_load_iris_shape():
    X, y = load_iris()
    assert X.shape == (150, 4)
    assert y.nunique() == 3


def test_make_blobs_dataset():
    X, y = make_blobs_dataset(n_samples=100, centers=3, seed=1)
    assert X.shape == (100, 2)
    assert len(np.unique(y)) == 3


def test_print_regression_metrics_values(capsys):
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 3.0])
    result = print_regression_metrics(y_true, y_pred)
    assert math.isclose(result["r2"], 1.0)
    assert math.isclose(result["rmse"], 0.0)


def test_print_classification_metrics_perfect(capsys):
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 1])
    result = print_classification_metrics(y_true, y_pred)
    assert math.isclose(result["accuracy"], 1.0)


def test_print_classification_metrics_with_prob(capsys):
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 1])
    y_prob = np.array([0.1, 0.9, 0.2, 0.8])
    result = print_classification_metrics(y_true, y_pred, y_prob=y_prob)
    assert "auc" in result
    assert result["auc"] > 0.9
