#!/usr/bin/env python3
"""
models/backend_bigru.py

BiGRU backend that accepts (B, T, input_dim) and returns per-time features
with dim = hidden_size * 2 (bidirectional GRU).

Per spec, input_dim should be 513 (512 features + 1 boundary token).
"""
import torch
import torch.nn as nn


class BackendBiGRU(nn.Module):
    def __init__(
        self,
        input_dim: int = 513,
        hidden_size: int = 1024,
        num_layers: int = 3,
        dropout: float = 0.2,
        bidirectional: bool = True,
    ):
        """
        Args:
            input_dim: expected input feature dim per time (513 per paper)
            hidden_size: hidden size per direction
            num_layers: number of GRU layers
            dropout: dropout between GRU layers (only active if num_layers>1)
            bidirectional: bidirectional GRU
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,  # input shape: (B, T, input_dim)
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        # output feature dim per time = hidden_size * num_directions
        self.out_dim = hidden_size * (2 if bidirectional else 1)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, T, input_dim)

        Returns:
            out: (B, T, out_dim)
        """
        # GRU accepts (B, T, input_dim)
        # default hidden state is zeros (num_layers * num_directions, B, hidden_size)
        out, _ = self.gru(x)  # out: (B, T, hidden_size * num_directions)
        return out  # (B, T, out_dim)
