"""Galerkin Attention Neural Operator — 线性注意力 O(N·d²)。

用于 token 级全局交互，替代标准 softmax attention。
"""

import torch as th
import torch.nn as nn


class GalerkinAttention(nn.Module):
    """单头 Galerkin 线性注意力：O = Q·(K^T·V) / N。"""

    def __init__(self, dim: int, hidden_mult: int = 2):
        super().__init__()
        inner_dim = dim * hidden_mult
        self.q_proj = nn.Linear(dim, inner_dim)
        self.k_proj = nn.Linear(dim, inner_dim)
        self.v_proj = nn.Linear(dim, inner_dim)
        self.out_proj = nn.Linear(inner_dim, dim)

    def forward(self, x: th.Tensor) -> th.Tensor:
        B, L, D = x.shape
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)
        KV = K.transpose(-1, -2) @ V
        out = Q @ KV / L
        return self.out_proj(out)


class AttnO(nn.Module):
    """Attention-based Neural Operator — Galerkin Attention + MLP + 残差。"""

    def __init__(self, dim: int, hidden_mult: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = GalerkinAttention(dim, hidden_mult)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: th.Tensor) -> th.Tensor:
        x = x + self.attn(self.norm(x))
        x = x + self.mlp(self.norm2(x))
        return x
