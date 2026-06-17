"""Small CNN for handwritten-digit classification (MNIST via torchvision or sklearn Digits).

Usage:
    python exercises/cnn_classifier/train.py [--epochs 3] [--fast] [--seed 42]

--fast       Use sklearn Digits (8×8, no download needed) instead of MNIST.
             Epochs default to 3 in fast mode.
--epochs N   Override number of training epochs.

Outputs:
    exercises/cnn_classifier/outputs/training_curve.png
    exercises/cnn_classifier/outputs/sample_predictions.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# ── Torch availability check ──────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    print(
        "ERROR: PyTorch is not installed.\n"
        "Install the CPU wheel with:\n"
        "  pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
        "Then re-run this script."
    )
    sys.exit(1)

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from utils import save_figure, set_seed

OUTPUT_DIR = Path(__file__).parent / "outputs"


# ── Model ─────────────────────────────────────────────────────────────────────

class DigitCNN(nn.Module):
    """Tiny CNN for 1-channel square images."""

    def __init__(self, img_size: int, n_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 2 * 2, 64),
            nn.ReLU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.classifier(self.features(x))


# ── Data loading ──────────────────────────────────────────────────────────────

def load_digits_data(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Load sklearn Digits (8×8) and return train/test tensors."""
    data = load_digits()
    X = data.images.astype(np.float32) / 16.0  # normalise to [0, 1]
    y = data.target.astype(np.int64)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    # shape: (N, 1, 8, 8)
    X_tr_t = torch.from_numpy(X_tr[:, None, :, :])
    X_te_t = torch.from_numpy(X_te[:, None, :, :])
    return X_tr_t, torch.from_numpy(y_tr), X_te_t, torch.from_numpy(y_te), 8


def load_mnist_data(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Download MNIST via torchvision and return train/test tensors."""
    try:
        from torchvision import datasets, transforms  # type: ignore
    except ImportError:
        raise ImportError("torchvision is required for MNIST. Use --fast for the offline Digits dataset.")

    tfm = transforms.Compose([transforms.ToTensor()])
    cache = Path.home() / ".cache" / "ml_foundations_data"
    train_ds = datasets.MNIST(root=cache, train=True, download=True, transform=tfm)
    test_ds = datasets.MNIST(root=cache, train=False, download=True, transform=tfm)
    # Subsample for speed
    rng = np.random.RandomState(seed)
    tr_idx = rng.choice(len(train_ds), 10_000, replace=False)
    te_idx = rng.choice(len(test_ds), 2_000, replace=False)
    X_tr = torch.stack([train_ds[i][0] for i in tr_idx])
    y_tr = torch.tensor([train_ds[i][1] for i in tr_idx])
    X_te = torch.stack([test_ds[i][0] for i in te_idx])
    y_te = torch.tensor([test_ds[i][1] for i in te_idx])
    return X_tr, y_tr, X_te, y_te, 28


# ── Training loop ─────────────────────────────────────────────────────────────

def train_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
        correct += (logits.argmax(1) == y_batch).sum().item()
        n += len(y_batch)
    return total_loss / n


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, n = 0, 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            correct += (model(X_batch).argmax(1) == y_batch).sum().item()
            n += len(y_batch)
    return correct / n


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_training_curve(train_losses: list[float], test_accs: list[float]) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(train_losses, marker="o", color="#3a86ff")
    ax1.set_title("Training Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax2.plot(test_accs, marker="o", color="#ef233c")
    ax2.set_title("Test Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    fig.tight_layout()
    return fig


def plot_sample_predictions(
    model: nn.Module,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    device: torch.device,
    n: int = 16,
) -> plt.Figure:
    model.eval()
    idxs = np.random.choice(len(X_te), n, replace=False)
    imgs = X_te[idxs].to(device)
    with torch.no_grad():
        preds = model(imgs).argmax(1).cpu().numpy()
    labels = y_te[idxs].numpy()

    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(8, rows * 2))
    for ax, img, pred, true in zip(axes.flat, imgs.cpu().numpy(), preds, labels):
        ax.imshow(img.squeeze(), cmap="gray")
        color = "green" if pred == true else "red"
        ax.set_title(f"pred={pred} true={true}", color=color, fontsize=8)
        ax.axis("off")
    fig.suptitle("Sample Predictions", fontsize=11)
    fig.tight_layout()
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CNN digit classifier")
    p.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    p.add_argument("--fast", action="store_true", help="Use sklearn Digits (no download, 8×8)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    use_fast = args.fast
    epochs = args.epochs if args.epochs is not None else (3 if use_fast else 5)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if use_fast:
        print("Loading sklearn Digits (8×8) …")
        X_tr, y_tr, X_te, y_te, img_size = load_digits_data(args.seed)
    else:
        print("Loading MNIST (downloading if needed) …")
        X_tr, y_tr, X_te, y_te, img_size = load_mnist_data(args.seed)

    n_classes = int(y_tr.max().item()) + 1
    print(f"Train: {len(X_tr)}, Test: {len(X_te)}, Classes: {n_classes}, Image: {img_size}×{img_size}")

    train_ds = TensorDataset(X_tr, y_tr)
    test_ds = TensorDataset(X_te, y_te)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    model = DigitCNN(img_size=img_size, n_classes=n_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    train_losses: list[float] = []
    test_accs: list[float] = []

    for epoch in range(1, epochs + 1):
        loss = train_model(model, train_loader, criterion, optimizer, device)
        acc = evaluate(model, test_loader, device)
        train_losses.append(loss)
        test_accs.append(acc)
        print(f"Epoch {epoch}/{epochs}  loss={loss:.4f}  test_acc={acc:.4f}")

    print(f"\nFinal test accuracy: {test_accs[-1]:.4f}")

    fig_curve = plot_training_curve(train_losses, test_accs)
    save_figure(fig_curve, OUTPUT_DIR / "training_curve.png")

    fig_preds = plot_sample_predictions(model, X_te, y_te, device)
    save_figure(fig_preds, OUTPUT_DIR / "sample_predictions.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
