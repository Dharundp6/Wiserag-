"""Hyperparameter tuning with Optuna on a small PyTorch MLP.

Trains an MLP on the sklearn Digits dataset and searches over
learning rate, hidden size, dropout, and weight decay.

Usage:
    python exercises/tuning/train.py [--n-trials 30] [--seed 42]

Outputs:
    exercises/tuning/outputs/best_params.json
    exercises/tuning/outputs/optuna_history.csv
    exercises/tuning/outputs/optimization_history.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# ── Optional dependency guards ────────────────────────────────────────────────
missing: list[str] = []
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    missing.append("torch")

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    missing.append("optuna")

if missing:
    print(
        f"ERROR: The following packages are required but not installed: {', '.join(missing)}\n"
        "Install them with:\n"
        "  pip install optuna\n"
        "  pip install torch --index-url https://download.pytorch.org/whl/cpu"
    )
    sys.exit(1)

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from utils import save_figure, set_seed

OUTPUT_DIR = Path(__file__).parent / "outputs"


# ── Model ─────────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    def __init__(self, in_features: int, hidden: int, n_classes: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.net(x)


# ── Objective ─────────────────────────────────────────────────────────────────

def make_objective(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    n_classes: int,
    device: torch.device,
    epochs: int = 10,
):
    def objective(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        hidden = trial.suggest_categorical("hidden", [64, 128, 256])
        dropout = trial.suggest_float("dropout", 0.0, 0.5)
        wd = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)

        model = MLP(X_tr.shape[1], hidden, n_classes, dropout).to(device)
        opt = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        criterion = nn.CrossEntropyLoss()
        ds = TensorDataset(X_tr, y_tr)
        loader = DataLoader(ds, batch_size=64, shuffle=True)

        model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                criterion(model(xb), yb).backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            preds = model(X_val.to(device)).argmax(1)
        acc = (preds.cpu() == y_val).float().mean().item()
        return acc

    return objective


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optuna HPO on MLP — Digits dataset")
    p.add_argument("--n-trials", type=int, default=30, help="Number of Optuna trials")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load data
    data = load_digits()
    X = data.data.astype(np.float32) / 16.0
    y = data.target.astype(np.int64)
    n_classes = int(y.max()) + 1

    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=args.seed, stratify=y)
    X_tr_t = torch.from_numpy(X_tr)
    y_tr_t = torch.from_numpy(y_tr)
    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val)

    print(f"Running {args.n_trials} Optuna trials …")
    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(
        make_objective(X_tr_t, y_tr_t, X_val_t, y_val_t, n_classes, device),
        n_trials=args.n_trials,
    )

    best = study.best_trial
    print(f"\nBest trial #{best.number}  val_acc={best.value:.4f}")
    print("Best params:", best.params)

    # ── Save best params ───────────────────────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    best_out = {"trial": best.number, "val_accuracy": best.value, "params": best.params}
    with open(OUTPUT_DIR / "best_params.json", "w") as f:
        json.dump(best_out, f, indent=2)
    print(f"Best params saved → {OUTPUT_DIR / 'best_params.json'}")

    # ── Save trial history CSV ────────────────────────────────────────────────
    csv_path = OUTPUT_DIR / "optuna_history.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["trial", "value"] + list(study.trials[0].params.keys()))
        for t in study.trials:
            writer.writerow([t.number, t.value] + list(t.params.values()))
    print(f"Trial history saved → {csv_path}")

    # ── Plot optimisation history ─────────────────────────────────────────────
    values = [t.value for t in study.trials]
    best_so_far = [max(values[: i + 1]) for i in range(len(values))]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(range(len(values)), values, s=12, alpha=0.6, color="#457b9d", label="Trial")
    ax.plot(range(len(best_so_far)), best_so_far, color="#e63946", linewidth=2, label="Best so far")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Validation Accuracy")
    ax.set_title("Optuna Optimisation History")
    ax.legend()
    save_figure(fig, OUTPUT_DIR / "optimization_history.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
