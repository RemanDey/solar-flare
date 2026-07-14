"""Evaluation metrics for the filament segmentation pipeline."""

import numpy as np


class DiceMeter:
    """Accumulates per-instance Dice scores and reports the mean.

    Args:
        eps: Small constant to avoid division by zero.
    """

    def __init__(self, eps: float = 1.0):
        self.eps = eps
        self.reset()

    def reset(self) -> None:
        self.intersection = 0.0
        self.union = 0.0
        self.count = 0

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        """Accumulate batch statistics.
        
        Args:
            pred: Binary prediction array (B, ...).
            target: Binary target array (B, ...).
        """
        inter = (pred * target).sum()
        s = pred.sum() + target.sum()
        self.intersection += inter
        self.union += s
        self.count += 1

    def dice(self) -> float:
        """Mean Dice score accumulated so far."""
        if self.count == 0:
            return 0.0
        return float((2.0 * self.intersection + self.eps) / (self.union + self.eps))
