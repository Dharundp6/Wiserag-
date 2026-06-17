"""Random-forest regression on the California Housing dataset.

Usage:
    python exercises/random_forest/train.py [--n-estimators 200] [--seed 42]

Outputs:
    exercises/random_forest/outputs/feature_importance.png
    exercises/random_forest/outputs/predictions.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from utils import load_california_housing, print_regression_metrics, save_figure, set_seed

OUTPUT_DIR = Path(__file__).parent / "outputs"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Random Forest Regression — California Housing")
    p.add_argument("--n-estimators", type=int, default=200)
    p.add_argument("--max-depth", type=int, default=None)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    print("Loading California Housing dataset …")
    X, y = load_california_housing()
    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed
    )

    print(f"Training RandomForest ({args.n_estimators} trees) …")
    model = RandomForestRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.seed,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\n--- Test-set metrics ---")
    print_regression_metrics(np.array(y_test), y_pred, label="RandomForest")

    # ── Feature importance bar chart ──────────────────────────────────────────
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(importances)), importances[order], color="#3a86ff")
    ax.set_xticks(range(len(importances)))
    ax.set_xticklabels([feature_names[i] for i in order], rotation=40, ha="right")
    ax.set_ylabel("Importance")
    ax.set_title("Random Forest — Feature Importances")
    save_figure(fig, OUTPUT_DIR / "feature_importance.png")

    # ── Actual vs predicted ───────────────────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(5, 5))
    ax2.scatter(y_test, y_pred, alpha=0.2, s=8, color="#ef233c")
    lim = (min(float(y_test.min()), float(y_pred.min())), max(float(y_test.max()), float(y_pred.max())))
    ax2.plot(lim, lim, "k--", linewidth=1)
    ax2.set_xlabel("Actual")
    ax2.set_ylabel("Predicted")
    ax2.set_title("Random Forest — Actual vs Predicted")
    save_figure(fig2, OUTPUT_DIR / "predictions.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
