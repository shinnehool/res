"""DiT Path — Patch‑level 语义通路。

处理 LR 原生分辨率（64×64, patch=4 → 256 tokens），输出 Scond 语义条件。
通过 AttnO∥WFNO 双分支捕获全局上下文，用于调节 UNet 各层。
"""

import math
import torch as th
import torch.nn as nn

from .attno import AttnO
from .wfno import WFNO
from .gfm import GatedFusion


def modulate(x: th.Tensor, scale: th.Tensor, shift: th.Tensor) -> th.Tensor:
    """AdaLN 调制。"""
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """DiT Block — 全局 AdaLN + AttnO∥WFNO + GFM + MLP。

    结构:
      Norm → AdaLN → AttnO ∥ WFNO → GFM(gate) → 残差
      Norm → AdaLN → MLP → 残差
    """

    def __init__(self, hidden_dim: int, num_heads: int = 4,
                 wfno_modes: int = 12, wfno_alpha: float = 0.7,
                 gate_hidden_mult: int = 1):
        super().__init__()
        D = hidden_dim

        self.norm1 = nn.RMSNorm(D)
        self.attn = AttnO(D, hidden_mult=2)
        self.wfno = WFNO(D, modes=wfno_modes, alpha=wfno_alpha)
        self.gate1 = GatedFusion(D, hidden_mult=gate_hidden_mult)

        self.norm2 = nn.RMSNorm(D)
        self.mlp = nn.Sequential(
            nn.Linear(D, D * 4),
            nn.GELU(),
            nn.Linear(D * 4, D),
        )

        self.adaLN_proj1 = nn.Sequential(
            nn.SiLU(),
            nn.Linear(D, D * 3),
        )
        self.adaLN_proj2 = nn.Sequential(
            nn.SiLU(),
            nn.Linear(D, D * 3),
        )

        # AdaLN init: weight=0, gate bias=1.0
        for proj in (self.adaLN_proj1, self.adaLN_proj2):
            nn.init.constant_(proj[-1].weight, 0)
            nn.init.constant_(proj[-1].bias, 0)
            proj[-1].bias.data[2 * D:] = 1.0

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        B, L, D = x.shape

        # Sub-block 1: AttnO ∥ WFNO
        params1 = self.adaLN_proj1(c)
        scale1, shift1, gate_a1 = params1.chunk(3, dim=-1)

        x_mod = modulate(self.norm1(x), scale1, shift1)

        v_attn = self.attn(x_mod)
        h = int(L ** 0.5)
        x_2d = x_mod.reshape(B, h, h, D) if h * h == L else x_mod.reshape(B, int(math.sqrt(L)), -1, D)
        if x_2d.shape[1] * x_2d.shape[2] != L:
            hw = int(math.sqrt(L))
            x_2d = x_mod.reshape(B, hw, hw, D)
        v_wfno = self.wfno(x_2d).reshape(B, L, D)
        v_fused = self.gate1(v_attn, v_wfno)
        x = x + gate_a1.unsqueeze(1) * v_fused

        # Sub-block 2: MLP
        params2 = self.adaLN_proj2(c)
        scale2, shift2, gate_a2 = params2.chunk(3, dim=-1)

        x_mod2 = modulate(self.norm2(x), scale2, shift2)
        v_mlp = self.mlp(x_mod2)
        x = x + gate_a2.unsqueeze(1) * v_mlp

        return x


class DiTPath(nn.Module):
    """DiT 语义通路 — LR → patch embedding → N×DiTBlock → Scond。

    Args:
        img_size: LR 尺寸 (64)
        patch_size: DiT patch 大小 (4 → 256 tokens)
        in_channels: 输入通道
        hidden_dim: token 维度
        num_heads: attention 头数（保留接口，AttnO 为单头线性注意力）
        n_layers: DiTBlock 层数
        time_embed_dim: 时间嵌入维度
        wfno_modes: WFNO 模态数
        wfno_alpha: Mode Rebalancing alpha
        gate_hidden_mult: GFM gate 隐藏层倍数
    """

    def __init__(self, img_size: int = 64, patch_size: int = 4,
                 in_channels: int = 1, hidden_dim: int = 256,
                 num_heads: int = 4, n_layers: int = 4,
                 time_embed_dim: int = 256,
                 wfno_modes: int = 12, wfno_alpha: float = 0.7,
                 gate_hidden_mult: int = 1):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        self.num_patches = (img_size // patch_size) ** 2

        self.patch_embed = nn.Linear(patch_size * patch_size * in_channels, hidden_dim)
        self.pos_embed = nn.Parameter(th.zeros(1, self.num_patches, hidden_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_dim=hidden_dim, num_heads=num_heads,
                     wfno_modes=wfno_modes, wfno_alpha=wfno_alpha,
                     gate_hidden_mult=gate_hidden_mult)
            for _ in range(n_layers)
        ])

        self.final_norm = nn.LayerNorm(hidden_dim)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # 跳过 AdaLN projection 末层（已在 DiTBlock 中初始化）
                if m in {b.adaLN_proj1[-1] for b in self.blocks} | \
                       {b.adaLN_proj2[-1] for b in self.blocks}:
                    continue
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, lr: th.Tensor, t_emb: th.Tensor) -> th.Tensor:
        B, C, H, W = lr.shape
        p = self.patch_size
        h, w = H // p, W // p

        # Patchify
        x_patches = lr.reshape(B, C, h, p, w, p)
        x_patches = x_patches.permute(0, 2, 4, 1, 3, 5)
        x_patches = x_patches.reshape(B, h * w, p * p * C)

        x = self.patch_embed(x_patches)
        x = x + self.pos_embed

        c = self.time_mlp(t_emb)

        for block in self.blocks:
            x = block(x, c)

        return self.final_norm(x)
