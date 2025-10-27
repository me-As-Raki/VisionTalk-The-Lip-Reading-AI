#!/usr/bin/env python3
"""
models/frontend3dcvt.py

3D-Convolutional Vision Transformer (3DCvT) frontend for GRID lipreading.

Inputs expected by forward():
    x : torch.Tensor with shape (B, T, C, H, W)

Returns:
    per_time_embeddings: torch.Tensor (B, T, embed_dim)
    conv_feature_map: torch.Tensor (B, embed_dim, T, H', W')  # useful for debugging
"""
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeExcite3D(nn.Module):
    """Simple Squeeze-and-Excitation for 3D conv outputs."""
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.fc1 = nn.Linear(channels, max(1, channels // reduction))
        self.fc2 = nn.Linear(max(1, channels // reduction), channels)
        self.activation = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, T, H, W)
        b, c, t, h, w = x.shape
        # squeeze: mean over T,H,W -> (B, C)
        s = x.mean(dim=(2, 3, 4))  # (B, C)
        s = self.activation(self.fc1(s))  # (B, C//r)
        s = self.sigmoid(self.fc2(s))     # (B, C)
        s = s.view(b, c, 1, 1, 1)         # (B, C, 1,1,1)
        return x * s                      # channel-wise scaling


class ConvStem3D(nn.Module):
    """3D conv stem per spec: Conv3d(kernel=[5,7,7], stride=[1,2,2], padding=[2,3,3]) -> BN -> ReLU"""
    def __init__(self, in_channels=1, out_channels=64):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=(5, 7, 7),
                              stride=(1, 2, 2), padding=(2, 3, 3), bias=False)
        self.bn = nn.BatchNorm3d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        # x: (B, C, T, H, W)
        x = self.conv(x)     # -> (B, out_channels, T, H/2, W/2)
        x = self.bn(x)
        x = self.act(x)
        return x             # (B,64,T,44,44) for input 88x88, stride spatial 2


class Frontend3DCvT(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        stem_out: int = 64,
        embed_dim: int = 512,
        num_blocks: int = 6,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
        pos_encoding: str = "learned",  # or "sin-cos"
        max_T: int = 75,
    ):
        """
        Args:
            in_channels: input channels (1 grayscale)
            stem_out: channels out of stem (64 per spec)
            embed_dim: transformer embedding dim (512 per spec)
            num_blocks: number of transformer blocks (6 per spec)
            num_heads: attention heads (8 per spec)
            mlp_ratio: FFN expansion ratio in transformer
            dropout: transformer dropout
            pos_encoding: 'learned' or 'sin-cos'
            max_T: maximum temporal length (for learned pos embedding)
        """
        super().__init__()
        self.stem = ConvStem3D(in_channels, stem_out)   # (B,64,T,44,44)

        # small conv block to increase receptive field and channels
        self.conv_block = nn.Sequential(
            nn.Conv3d(stem_out, stem_out * 2, kernel_size=(3, 3, 3),
                      stride=(1, 2, 2), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(stem_out * 2),
            nn.ReLU(inplace=True),
        )  # -> (B,128,T,22,22)

        # Squeeze-and-Excitation
        self.se = SqueezeExcite3D(stem_out * 2, reduction=16)

        # conv projection to embed_dim (per-channel projection)
        self.conv_proj = nn.Conv3d(stem_out * 2, embed_dim, kernel_size=1, stride=1, padding=0, bias=False)
        # after conv_proj -> (B,embed_dim,T,22,22)

        # Transformer encoder over temporal tokens (sequence length T)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * mlp_ratio,
            dropout=dropout,
            activation="gelu",
            batch_first=True,  # we will feed (B, T, C)
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_blocks)

        # positional encoding
        if pos_encoding == "learned":
            # learned positional embedding for up to max_T tokens
            self.pos_embed = nn.Parameter(torch.randn(1, max_T, embed_dim))
            self.pos_encoding_type = "learned"
        else:
            self.pos_embed = None
            self.pos_encoding_type = "sin-cos"

        # LayerNorm on final embeddings (per-token)
        self.ln = nn.LayerNorm(embed_dim)

        # store settings
        self.embed_dim = embed_dim
        self.max_T = max_T

    def forward(self, x: torch.Tensor):
        """
        Forward pass.

        Args:
            x: torch.Tensor (B, T, C, H, W)

        Returns:
            per_time_emb: torch.Tensor (B, T, embed_dim)
            conv_feature_map: torch.Tensor (B, embed_dim, T, H', W')  # useful for debugging
        """
        # -------------------------
        # 0) Input shape check / permute
        # -------------------------
        # x_orig: (B, T, C, H, W)
        B, T, C, H, W = x.shape
        # Permute to (B, C, T, H, W) for Conv3d
        x = x.permute(0, 2, 1, 3, 4).contiguous()  # -> (B, C, T, H, W)

        # -------------------------
        # 1) Stem conv
        # -------------------------
        # after stem: (B, 64, T, H/2, W/2)
        x = self.stem(x)  # -> (B,64,T,44,44) if input H=W=88
        # comment: Tensor shape here is (B,64,T,44,44)

        # -------------------------
        # 2) Conv block to increase channels
        # -------------------------
        # after conv_block: (B, 128, T, 22, 22)
        x = self.conv_block(x)  # -> (B,128,T,22,22)

        # -------------------------
        # 3) SE block
        # -------------------------
        x = self.se(x)  # -> (B,128,T,22,22) (channel-wise scaled)

        # -------------------------
        # 4) Conv projection to embed_dim
        # -------------------------
        # conv_proj: (B, embed_dim, T, 22, 22)
        x = self.conv_proj(x)
        # comment: shape now is (B, embed_dim, T, H', W') with H'=22, W'=22

        # Save conv feature map for debugging if needed
        conv_feat = x

        # -------------------------
        # 5) Spatial pooling -> per-time vectors
        # -------------------------
        # Pool over H and W by mean to preserve temporal length:
        # x.mean(dim=(3,4)) -> (B, embed_dim, T)
        # then permute to (B, T, embed_dim)
        x = x.mean(dim=(3, 4))   # -> (B, embed_dim, T)
        x = x.permute(0, 2, 1).contiguous()  # -> (B, T, embed_dim)
        # comment: per-time token sequence shape: (B, T, D=embed_dim)

        # -------------------------
        # 6) Positional encoding
        # -------------------------
        if self.pos_encoding_type == "learned":
            if T > self.max_T:
                raise ValueError(f"Input T={T} exceeds max_T={self.max_T} for learned pos embedding.")
            pos = self.pos_embed[:, :T, :]  # (1, T, D)
            x = x + pos  # broadcast over batch
        else:
            # sin-cos (not implemented in detail here; learned is default)
            pass

        # -------------------------
        # 7) Transformer encoder (temporal)
        # Input: (B, T, D), Output: (B, T, D)
        # -------------------------
        x = self.transformer(x)  # -> (B, T, D)

        # -------------------------
        # 8) Final LayerNorm
        # -------------------------
        x = self.ln(x)  # -> (B, T, D)

        # per_time_emb returned for backend
        per_time_emb = x  # shape: (B, T, embed_dim)

        return per_time_emb, conv_feat
