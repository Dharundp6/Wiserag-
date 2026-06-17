"""Smoke test: linear_regression script produces expected-shaped outputs on tiny data."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.data import load_california_housing
from utils.metrics import print_regression_metrics


def test_linear_regression_metrics_reasonable():
    """Check that Ridge on the real dataset gives R2 > 0.5 (basic sanity)."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    X, y = load_california_housing()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)
    model = Ridge(alpha=1.0)
    model.fit(X_tr_s, y_tr)
    y_pred = model.predict(X_te_s)
    metrics = print_regression_metrics(np.array(y_te), y_pred)
    assert metrics["r2"] > 0.5, f"Expected R2 > 0.5, got {metrics['r2']}"
    assert metrics["rmse"] < 5.0, f"Expected RMSE < 5.0, got {metrics['rmse']}"


def test_linear_regression_main_runs(tmp_path, monkeypatch):
    """Run the train.py main() with a tiny mock dataset; verify it doesn't crash."""
    import exercises.linear_regression.train as lr_module

    # Patch output dir so we don't write to the real outputs folder
    monkeypatch.setattr(lr_module, "OUTPUT_DIR", tmp_path)

    # Patch argparse to supply controlled args
    with patch("sys.argv", ["train.py", "--test-size", "0.3", "--seed", "7"]):
        # Patch load_california_housing to return tiny data
        tiny_X_np = np.random.default_rng(7).random((50, 8))
        tiny_y_np = np.random.default_rng(7).random(50)

        import pandas as pd
        tiny_X = pd.DataFrame(tiny_X_np, columns=[f"f{i}" for i in range(8)])
        tiny_y = pd.Series(tiny_y_np)

        with patch("exercises.linear_regression.train.load_california_housing", return_value=(tiny_X, tiny_y)):
            lr_module.main()

    assert (tmp_path / "predictions.png").exists()
