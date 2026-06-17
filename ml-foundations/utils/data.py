"""Dataset loading helpers wrapping scikit-learn bundled datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn import datasets


def load_california_housing() -> tuple[pd.DataFrame, pd.Series]:
    """Return California housing features and target as (X, y)."""
    data = datasets.fetch_california_housing(as_frame=True)
    return data.data, data.target


def load_breast_cancer() -> tuple[pd.DataFrame, pd.Series]:
    """Return breast-cancer features and binary target as (X, y)."""
    data = datasets.load_breast_cancer(as_frame=True)
    return data.data, data.target


def load_iris() -> tuple[pd.DataFrame, pd.Series]:
    """Return iris features and target as (X, y)."""
    data = datasets.load_iris(as_frame=True)
    return data.data, data.target


def make_blobs_dataset(
    n_samples: int = 300,
    n_features: int = 2,
    centers: int = 4,
    cluster_std: float = 0.8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate isotropic Gaussian blobs for clustering exercises."""
    X, y = datasets.make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=centers,
        cluster_std=cluster_std,
        random_state=seed,
    )
    return X, y
