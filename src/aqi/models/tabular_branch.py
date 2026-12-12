"""Tabular MLP branch."""

from __future__ import annotations

import torch.nn as nn


class TabularMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, out_dim: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)