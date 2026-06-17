"""Linear regression on the California Housing dataset.

Usage:
    python exercises/linear_regression/train.py [--test-size 0.2] [--seed 42]

Outputs:
    exercises/linear_regression/outputs/predictions.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a top-level script without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils import (
    load_california_housing,
    print_regression_metrics,
    save_figure,
    set_seed,
)

OUTPUT_DIR = Path(__file__).parent / "outputs"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ridge regression — California Housing")
    p.add_argument("--test-size", type=float, default=0.2, help="Fraction for test split")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--alpha", type=float, default=1.0, help="Ridge regularisation strength")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    print("Loading California Housing dataset …")
    X, y = load_california_housing()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = Ridge(alpha=args.alpha)
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    print("\n--- Test-set metrics ---")
    print_regression_metrics(np.array(y_test), y_pred, label="Ridge")

    # ── Actual vs predicted scatter ───────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_test, y_pred, alpha=0.3, s=10, color="#3a86ff")
    lim = (min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max()))
    ax.plot(lim, lim, "r--", linewidth=1.2, label="Perfect fit")
    ax.set_xlabel("Actual median house value ($100k)")
    ax.set_ylabel("Predicted")
    ax.set_title("Ridge Regression — Actual vs Predicted")
    ax.legend()
    save_figure(fig, OUTPUT_DIR / "predictions.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
