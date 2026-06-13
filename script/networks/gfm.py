"""Gated Fusion Mechanism — 自适应门控融合 Attention + WFNO 两个分支。"""

import torch as th
import torch.nn as nn


class GatedFusion(nn.Module):
    """门控融合：G = σ(Conv1d([v_a, v_w]))，v_fused = G⊙v_a + (1-G)⊙v_w。"""

    def __init__(self, dim: int, hidden_mult: int = 1):
        super().__init__()
        inner_dim = dim * hidden_mult if hidden_mult > 0 else dim
        self.gate_conv = nn.Sequential(
            nn.Conv1d(dim * 2, inner_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(inner_dim, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, v_a: th.Tensor, v_w: th.Tensor) -> th.Tensor:
        cat = th.cat([v_a, v_w], dim=-1)
        cat = cat.transpose(-1, -2)
        G = self.gate_conv(cat).transpose(-1, -2)
        return G * v_a + (1.0 - G) * v_w
