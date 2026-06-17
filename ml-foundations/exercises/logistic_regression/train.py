"""Logistic regression binary classifier on the Breast Cancer dataset.

Usage:
    python exercises/logistic_regression/train.py [--test-size 0.2] [--seed 42]

Outputs:
    exercises/logistic_regression/outputs/roc_curve.png
    exercises/logistic_regression/outputs/confusion_matrix.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils import (
    load_breast_cancer,
    print_classification_metrics,
    save_figure,
    set_seed,
)

OUTPUT_DIR = Path(__file__).parent / "outputs"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Logistic Regression — Breast Cancer")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--C", dest="C", type=float, default=1.0, help="Inverse regularisation strength")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    print("Loading Breast Cancer dataset …")
    X, y = load_breast_cancer()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(C=args.C, max_iter=1000, random_state=args.seed)
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    y_prob = model.predict_proba(X_test_s)[:, 1]

    print("\n--- Test-set metrics ---")
    print_classification_metrics(np.array(y_test), y_pred, y_prob=y_prob, label="LogReg")

    # ── ROC curve ─────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax, name="Logistic Regression")
    ax.set_title("ROC Curve — Breast Cancer")
    save_figure(fig, OUTPUT_DIR / "roc_curve.png")

    # ── Confusion matrix ──────────────────────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax2, colorbar=False)
    ax2.set_title("Confusion Matrix")
    save_figure(fig2, OUTPUT_DIR / "confusion_matrix.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
