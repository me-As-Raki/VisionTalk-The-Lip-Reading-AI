#!/usr/bin/env python3
"""
models/lipreading_model.py

Wrapper that composes Frontend3DCvT + BackendBiGRU and final linear projection
to vocabulary logits. Implements the 513-dim "word boundary" token concatenation
(as required by the paper).
"""
import torch
import torch.nn as nn
from typing import Tuple

# import frontend and backend (assumes package structure)
from models.frontend3dcvt import Frontend3DCvT
from models.backend_bigru import BackendBiGRU


def init_weights(m):
    """Initialize weights for conv/linear/bn similar to examples in literature."""
    if isinstance(m, (nn.Conv3d, nn.Conv2d)):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if getattr(m, "bias", None) is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if getattr(m, "bias", None) is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, (nn.BatchNorm3d, nn.BatchNorm2d)):
        if getattr(m, "weight", None) is not None:
            nn.init.constant_(m.weight, 1)
        if getattr(m, "bias", None) is not None:
            nn.init.constant_(m.bias, 0)


class LipreadingModel(nn.Module):
    def __init__(self, frontend: Frontend3DCvT, backend: BackendBiGRU, vocab_size: int):
        """
        Args:
            frontend: Frontend3DCvT instance producing (B,T,512)
            backend: BackendBiGRU instance expecting input dim 513
            vocab_size: output vocabulary size for final logits
        """
        super().__init__()
        self.frontend = frontend
        self.backend = backend
        # final fc: backend.out_dim -> vocab_size
        self.final_fc = nn.Linear(self.backend.out_dim, vocab_size)

    def forward(self, video_tensor: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            video_tensor: (B, T, C, H, W) float32 normalized [0,1]
        Returns:
            logits: (B, T, vocab_size)
        """
        # 1) frontend -> per_time_emb (B, T, 512)
        per_time_emb, conv_feat = self.frontend(video_tensor)  # per_time_emb: (B, T, 512)

        # 2) Create boundary token (ones) and concat to expand to 513
        # boundary_token shape: (B, T, 1)
        boundary_token = torch.ones(
            (per_time_emb.shape[0], per_time_emb.shape[1], 1),
            device=per_time_emb.device,
            dtype=per_time_emb.dtype,
        )
        # features_with_boundary: (B, T, 513)
        features_with_boundary = torch.cat([per_time_emb, boundary_token], dim=2)

        # 3) backend GRU -> (B, T, backend.out_dim)
        backend_out = self.backend(features_with_boundary)  # (B, T, 2048)

        # 4) final fc -> logits (B, T, vocab_size)
        logits = self.final_fc(backend_out)  # (B, T, vocab_size)

        return logits


def create_model(
    vocab_size: int,
    frontend_cfg: dict = None,
    backend_cfg: dict = None,
) -> LipreadingModel:
    """Convenience factory with sensible defaults matching the spec."""
    frontend_cfg = frontend_cfg or {}
    backend_cfg = backend_cfg or {}

    frontend = Frontend3DCvT(**frontend_cfg)
    backend = BackendBiGRU(**backend_cfg)
    model = LipreadingModel(frontend=frontend, backend=backend, vocab_size=vocab_size)
    return model
