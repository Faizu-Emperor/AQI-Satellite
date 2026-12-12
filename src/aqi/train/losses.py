"""Training losses."""

from __future__ import annotations

import torch.nn as nn


def huber_loss(delta: float = 1.0) -> nn.SmoothL1Loss:
    return nn.SmoothL1Loss(beta=delta)