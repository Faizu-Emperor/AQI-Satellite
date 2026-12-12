"""Training callbacks."""

from __future__ import annotations


class EarlyStopping:
    def __init__(self, patience: int = 8, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best: float | None = None
        self.bad_epochs = 0
        self.should_stop = False

    def step(self, metric: float) -> bool:
        """Lower is better (e.g. val RMSE). Returns True if improved."""
        if self.best is None or metric < self.best - self.min_delta:
            self.best = metric
            self.bad_epochs = 0
            return True
        self.bad_epochs += 1
        if self.bad_epochs >= self.patience:
            self.should_stop = True
        return False