"""Smoke test: clustering script produces outputs on small synthetic data."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_clustering_run_blobs(tmp_path, monkeypatch):
    import exercises.clustering.train as cl_module

    monkeypatch.setattr(cl_module, "OUTPUT_DIR", tmp_path)

    with patch("sys.argv", ["train.py", "--dataset", "blobs", "--seed", "0"]):
        cl_module.main()

    assert (tmp_path / "kmeans.png").exists()
    assert (tmp_path / "dbscan.png").exists()


def test_clustering_run_iris(tmp_path, monkeypatch):
    import exercises.clustering.train as cl_module

    monkeypatch.setattr(cl_module, "OUTPUT_DIR", tmp_path)

    with patch("sys.argv", ["train.py", "--dataset", "iris", "--seed", "1"]):
        cl_module.main()

    assert (tmp_path / "kmeans.png").exists()
    assert (tmp_path / "dbscan.png").exists()


def test_silhouette_score_blobs():
    """Blobs with well-separated clusters should score > 0.5."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    from utils.data import make_blobs_dataset

    X, _ = make_blobs_dataset(n_samples=200, centers=4, cluster_std=0.5, seed=99)
    from sklearn.preprocessing import StandardScaler
    X_s = StandardScaler().fit_transform(X)
    labels = KMeans(n_clusters=4, random_state=0, n_init="auto").fit_predict(X_s)
    score = silhouette_score(X_s, labels)
    assert score > 0.5, f"Expected silhouette > 0.5, got {score}"
