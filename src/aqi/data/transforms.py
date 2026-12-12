"""Satellite-safe patch augmentations (train only)."""

from __future__ import annotations

import random

import torch


class SatelliteTrainAugment:
    """Random flips, 90° rotations, small shift crop, mild Gaussian noise."""

    def __init__(self, noise_std: float = 0.02, max_shift_frac: float = 0.06) -> None:
        self.noise_std = noise_std
        self.max_shift_frac = max_shift_frac

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        # tensor: (C, H, W)
        if random.random() < 0.5:
            tensor = torch.flip(tensor, dims=[2])
        if random.random() < 0.5:
            tensor = torch.flip(tensor, dims=[1])
        k = random.randint(0, 3)
        if k:
            tensor = torch.rot90(tensor, k, dims=[1, 2])

        _, h, w = tensor.shape
        shift_y = int(random.uniform(-self.max_shift_frac, self.max_shift_frac) * h)
        shift_x = int(random.uniform(-self.max_shift_frac, self.max_shift_frac) * w)
        if shift_y or shift_x:
            tensor = torch.roll(tensor, shifts=(shift_y, shift_x), dims=(1, 2))

        if self.noise_std > 0:
            tensor = tensor + torch.randn_like(tensor) * self.noise_std
        return tensor


class NoAugment:
    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor