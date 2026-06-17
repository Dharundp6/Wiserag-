"""Reproducibility helpers."""

import random

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility across numpy and random."""
    random.seed(seed)
    np.random.seed(seed)
    # Torch seed set only when torch is available
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
