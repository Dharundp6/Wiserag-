"""K-Means and DBSCAN clustering comparison.

Usage:
    python exercises/clustering/train.py [--dataset blobs|iris] [--seed 42]

Outputs:
    exercises/clustering/outputs/kmeans.png
    exercises/clustering/outputs/dbscan.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from utils import load_iris, make_blobs_dataset, save_figure, set_seed

OUTPUT_DIR = Path(__file__).parent / "outputs"

PALETTE = [
    "#e63946", "#457b9d", "#2a9d8f", "#e9c46a",
    "#f4a261", "#264653", "#a8dadc", "#6d6875",
]


def scatter_clusters(X: np.ndarray, labels: np.ndarray, title: str) -> plt.Figure:
    """Return a 2-D scatter coloured by cluster label."""
    fig, ax = plt.subplots(figsize=(6, 5))
    unique = np.unique(labels)
    for i, lbl in enumerate(unique):
        mask = labels == lbl
        color = "#aaaaaa" if lbl == -1 else PALETTE[i % len(PALETTE)]
        name = "Noise" if lbl == -1 else f"Cluster {lbl}"
        ax.scatter(X[mask, 0], X[mask, 1], s=18, alpha=0.7, color=color, label=name)
    ax.set_title(title)
    ax.legend(markerscale=1.5, fontsize=8)
    return fig


def run(X: np.ndarray, k: int, seed: int) -> None:
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    # ── K-Means ───────────────────────────────────────────────────────────────
    km = KMeans(n_clusters=k, random_state=seed, n_init="auto")
    km_labels = km.fit_predict(X_s)
    km_sil = silhouette_score(X_s, km_labels)
    print(f"K-Means   (k={k})  silhouette = {km_sil:.4f}")
    fig_km = scatter_clusters(X_s, km_labels, f"K-Means (k={k})  sil={km_sil:.3f}")
    save_figure(fig_km, OUTPUT_DIR / "kmeans.png")

    # ── DBSCAN ────────────────────────────────────────────────────────────────
    db = DBSCAN(eps=0.5, min_samples=5)
    db_labels = db.fit_predict(X_s)
    n_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    noise_pts = (db_labels == -1).sum()
    if n_clusters > 1:
        db_sil = silhouette_score(X_s, db_labels)
        sil_str = f"{db_sil:.4f}"
    else:
        db_sil = float("nan")
        sil_str = "n/a (only 1 cluster found)"
    print(f"DBSCAN    clusters={n_clusters}, noise={noise_pts}, silhouette = {sil_str}")
    fig_db = scatter_clusters(X_s, db_labels, f"DBSCAN  clusters={n_clusters}  sil={sil_str}")
    save_figure(fig_db, OUTPUT_DIR / "dbscan.png")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="K-Means + DBSCAN clustering")
    p.add_argument("--dataset", choices=["blobs", "iris"], default="blobs")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.dataset == "iris":
        print("Loading Iris dataset …")
        X_df, _ = load_iris()
        X = X_df.values[:, :2]  # first two features for 2-D plots
        k = 3
    else:
        print("Generating blobs dataset …")
        X, _ = make_blobs_dataset(seed=args.seed)
        k = 4

    print(f"Dataset shape: {X.shape}\n")
    run(X, k=k, seed=args.seed)
    print("\nDone.")


if __name__ == "__main__":
    main()
