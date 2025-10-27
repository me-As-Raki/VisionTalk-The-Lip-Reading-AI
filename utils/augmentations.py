# utils/augmentations.py
"""
Simple augmentation helpers for lipreading data.

Each augmentation expects / returns torch tensors with shape (T, C, H, W).
Keep augmentations simple and deterministic-seed friendly for reproducibility.
"""

import random
import torch
import torchvision.transforms.functional as TF


class RandomHorizontalFlip:
    """Randomly flip the whole clip horizontally with probability p."""
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, clip: torch.Tensor):
        # clip: (T, C, H, W)
        if random.random() < self.p:
            # flip each frame
            # torchvision.functional.hflip expects (C,H,W)
            flipped = [TF.hflip(frame) for frame in clip]
            return torch.stack(flipped, dim=0)
        return clip


class ToFloatNormalize:
    """Ensure dtype float32 and optionally normalize by mean/std (per-channel)."""
    def __init__(self, mean=0.0, std=1.0):
        self.mean = mean
        self.std = std

    def __call__(self, clip: torch.Tensor):
        # clip: (T, C, H, W) possibly float in [0,1] or uint8
        if not torch.is_floating_point(clip):
            clip = clip.float() / 255.0
        if self.mean != 0.0 or self.std != 1.0:
            clip = (clip - self.mean) / self.std
        return clip
