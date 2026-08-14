"""
Temporal sign classifier: a BiGRU encoder over per-frame keypoint vectors
followed by attention pooling and a linear classification head.

Input:  (B, T, F) keypoint sequences (F = pose+hands feature dim, see
         src/cv/keypoints.py::FEATURE_DIM), plus a (B, T) boolean mask for
         padded frames.
Output: (B, n_classes) logits.

A BiGRU was chosen over a full Transformer because LSA64 sequences are short
(~30-80 frames) and the training set is modest (a few thousand clips from 7
signers) — a lighter recurrent model trains reliably on CPU without
overfitting as fast as a multi-head attention stack would on this little
data. The architecture is swappable; src/training/train.py accepts
`--arch {gru,transformer}`.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class AttentionPool(nn.Module):
    """Learned attention pooling over the time axis, mask-aware."""

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D), mask: (B, T) with True = valid frame
        scores = self.proj(x).squeeze(-1)  # (B, T)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # (B, T, 1)
        pooled = (x * weights).sum(dim=1)  # (B, D)
        return pooled


class GRUSignClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.gru = nn.GRU(
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.pool = AttentionPool(hidden_dim * 2)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        x = self.input_proj(x)
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=x.size(1)
        )
        pooled = self.pool(out, mask)
        return self.head(pooled)


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TransformerSignClassifier(nn.Module):
    """Alternative temporal-modeling architecture: Transformer encoder."""

    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool = AttentionPool(d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        x = self.input_proj(x)
        x = self.pos_enc(x)
        out = self.encoder(x, src_key_padding_mask=~mask)
        pooled = self.pool(out, mask)
        return self.head(pooled)


def build_model(arch: str, input_dim: int, n_classes: int, **kwargs) -> nn.Module:
    if arch == "gru":
        return GRUSignClassifier(input_dim, n_classes, **kwargs)
    if arch == "transformer":
        return TransformerSignClassifier(input_dim, n_classes, **kwargs)
    raise ValueError(f"Unknown arch: {arch}")
