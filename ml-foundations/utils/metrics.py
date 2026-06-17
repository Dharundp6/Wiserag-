"""Metric computation and printing helpers."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def print_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, label: str = "") -> dict[str, float]:
    """Compute and print R2 and RMSE; return a dict of the values."""
    r2 = r2_score(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    prefix = f"[{label}] " if label else ""
    print(f"{prefix}R2  = {r2:.4f}")
    print(f"{prefix}RMSE = {rmse:.4f}")
    return {"r2": r2, "rmse": rmse}


def print_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    label: str = "",
) -> dict[str, float]:
    """Compute and print accuracy (and AUC if probabilities supplied)."""
    acc = accuracy_score(y_true, y_pred)
    prefix = f"[{label}] " if label else ""
    print(f"{prefix}Accuracy = {acc:.4f}")
    results: dict[str, float] = {"accuracy": acc}
    if y_prob is not None:
        try:
            auc = roc_auc_score(y_true, y_prob)
            print(f"{prefix}AUC      = {auc:.4f}")
            results["auc"] = auc
        except ValueError as exc:
            print(f"{prefix}AUC could not be computed: {exc}")
    return results
