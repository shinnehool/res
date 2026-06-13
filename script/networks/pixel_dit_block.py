"""PixelDiTBlock — 像素级 Transformer Block（替换 UNet 中的 Swin）。

结构: GroupNorm → AdaLN(Scond) → [Compaction→AttnO∥WFNO→GFM→Expand] → 残差
      GroupNorm → AdaLN(Scond) → ConvMLP → 残差

对所有分辨率统一 compact 到 256 tokens，compact_dim=256。
"""

import math
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from .attno import AttnO
from .wfno import WFNO
from .gfm import GatedFusion


def _num_groups(ch: int) -> int:
    for g in [8, 6, 4, 3, 2, 1]:
        if ch % g == 0:
            return g
    return 1


class PixelDiTBlock(nn.Module):
    """像素级 DiT Block — 替换 Swin Transformer BasicLayer。

    Args:
        ch: 输入通道数
        s_cond_dim: Scond 语义 token 维度（来自 DiT Path）
        compact_dim: compaction 后的 token 维度
        compaction_ratio: 压缩比（0 表示不压缩，直接 token 化）
        wfno_modes: WFNO 模态数
        wfno_alpha: WFNO Mode Rebalancing alpha
        attn_hidden_mult: AttnO 隐藏层倍数
        gfm_hidden_mult: GFM gate 隐藏层倍数
        mlp_expansion: MLP 隐藏层倍数
    """

    def __init__(self, ch: int, s_cond_dim: int = 256,
                 compact_dim: int = 256, compaction_ratio: int = 0,
                 wfno_modes: int = 12, wfno_alpha: float = 0.7,
                 attn_hidden_mult: int = 2, gfm_hidden_mult: int = 1,
                 mlp_expansion: int = 4):
        super().__init__()
        self.ch = ch
        self.compaction_ratio = compaction_ratio
        self.compact = compaction_ratio > 1
        self.n_stages = int(math.log2(compaction_ratio)) if self.compact else 0

        # ── Sub-block 1 ──
        num_groups = _num_groups(ch)
        self.norm1 = nn.GroupNorm(num_groups=num_groups, num_channels=ch)
        self.norm1_compact = nn.GroupNorm(num_groups=_num_groups(compact_dim),
                                          num_channels=compact_dim) if self.compact else None

        if self.compact:
            self.compaction = _make_compaction(ch, compact_dim, self.n_stages)

        self.attno = AttnO(compact_dim, hidden_mult=attn_hidden_mult)
        self.wfno = WFNO(compact_dim, modes=min(wfno_modes, compact_dim),
                         alpha=wfno_alpha)
        self.gate1 = GatedFusion(compact_dim, hidden_mult=gfm_hidden_mult)

        if self.compact:
            self.expand = _make_expand(compact_dim, ch, self.n_stages)
            self.expand_smooth = nn.Conv2d(ch, ch, 3, padding=1)
            nn.init.constant_(self.expand_smooth.weight, 0)
            nn.init.constant_(self.expand_smooth.bias, 0)

        # ── Sub-block 2 ──
        self.norm2 = nn.GroupNorm(num_groups=num_groups, num_channels=ch)
        mlp_hidden = ch * mlp_expansion
        self.mlp = nn.Sequential(
            nn.Conv2d(ch, mlp_hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(mlp_hidden, ch, 3, padding=1),
        )

        # ── AdaLN 投影（Scond → per-channel 调制参数）──
        self.adaLN = nn.Sequential(
            nn.Linear(s_cond_dim, s_cond_dim),
            nn.SiLU(),
            nn.Linear(s_cond_dim, 6 * ch),
        )
        nn.init.constant_(self.adaLN[-1].weight, 0)
        nn.init.constant_(self.adaLN[-1].bias, 0)
        self.adaLN[-1].bias.data[2 * ch:3 * ch] = 1.0  # gate1 = 1
        self.adaLN[-1].bias.data[5 * ch:6 * ch] = 1.0  # gate2 = 1

    def forward(self, x: th.Tensor, s_cond: th.Tensor) -> th.Tensor:
        """x: (B, C, H, W) feature map, s_cond: (B, L_s, D_s)."""
        B, C, H, W = x.shape
        B_s, L_s, D_s = s_cond.shape
        h_s = w_s = int(L_s ** 0.5)  # 16 for 256-token DiT output (64/4=16)

        # Per-token AdaLN → spatial upsample → per-pixel modulation
        # s_cond tokens preserve LR spatial layout: token[i,j] ↔ LR patch[i,j]
        params = self.adaLN(s_cond)                        # (B, L_s, 6*C)
        params = params.reshape(B_s, h_s, w_s, 6, C)       # (B, h_s, w_s, 6, C)
        params = params.permute(0, 3, 4, 1, 2).reshape(    # (B, 6*C, h_s, w_s)
            B_s, 6 * C, h_s, w_s)
        params = F.interpolate(params, size=(H, W),
                               mode='bilinear', align_corners=False)
        params = params.reshape(B_s, 6, C, H, W)            # (B, 6, C, H, W)
        params = params.permute(0, 3, 4, 1, 2)              # (B, H, W, 6, C)
        scale1 = params[..., 0, :].permute(0, 3, 1, 2)     # (B, C, H, W)
        shift1 = params[..., 1, :].permute(0, 3, 1, 2)
        gate1  = params[..., 2, :].permute(0, 3, 1, 2)
        scale2 = params[..., 3, :].permute(0, 3, 1, 2)
        shift2 = params[..., 4, :].permute(0, 3, 1, 2)
        gate2  = params[..., 5, :].permute(0, 3, 1, 2)

        # ── Sub-block 1: AttnO ∥ WFNO ──
        shortcut = x
        x_norm = self.norm1(x)
        x_mod = x_norm * (1.0 + scale1) + shift1

        if self.compact:
            x_cmp = self.compaction(x_mod)                  # (B, compact_dim, h, w)
            n_tokens = x_cmp.shape[2] * x_cmp.shape[3]
            x_cmp_flat = x_cmp.flatten(2).transpose(1, 2)  # (B, N, compact_dim)

            v_attn = self.attno(x_cmp_flat)
            h_c, w_c = x_cmp.shape[2], x_cmp.shape[3]
            v_wfno = self.wfno(x_cmp.permute(0, 2, 3, 1)).flatten(1, 2)  # (B, N, D)

            v_fused = self.gate1(v_attn, v_wfno)           # (B, N, compact_dim)

            v_exp = v_fused.transpose(1, 2).reshape(B, -1, h_c, w_c)
            v_exp = self.expand(v_exp)                      # (B, C, H, W)
            v_exp = self.expand_smooth(v_exp)
        else:
            # 无 compaction：直接把像素当 token 做 attention
            n_tokens = H * W
            x_flat = x_mod.flatten(2).transpose(1, 2)       # (B, H*W, C)
            x_2d = x_mod.permute(0, 2, 3, 1)                 # (B, H, W, C)

            v_attn = self.attno(x_flat)
            v_wfno = self.wfno(x_2d).flatten(1, 2)

            v_fused = self.gate1(v_attn, v_wfno)
            v_exp = v_fused.transpose(1, 2).reshape(B, C, H, W)

        x = shortcut + gate1 * v_exp

        # ── Sub-block 2: ConvMLP ──
        shortcut2 = x
        x_norm2 = self.norm2(x)
        x_mod2 = x_norm2 * (1.0 + scale2) + shift2
        v_mlp = self.mlp(x_mod2)
        x = shortcut2 + gate2 * v_mlp

        return x


def _make_compaction(in_ch: int, out_ch: int, n_stages: int) -> nn.Sequential:
    layers = []
    cur_ch = in_ch
    for i in range(n_stages):
        next_ch = min(cur_ch * 2, out_ch) if i < n_stages - 1 else out_ch
        layers.append(nn.Conv2d(cur_ch, next_ch, 3, 2, 1))
        layers.append(nn.GELU())
        cur_ch = next_ch
    return nn.Sequential(*layers)


def _make_expand(in_ch: int, out_ch: int, n_stages: int) -> nn.Sequential:
    layers = []
    cur_ch = in_ch
    for i in range(n_stages):
        next_ch = max(cur_ch // 2, out_ch) if i < n_stages - 1 else out_ch
        layers.append(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False))
        layers.append(nn.Conv2d(cur_ch, next_ch, 3, 1, 1))
        layers.append(nn.GELU())
        cur_ch = next_ch
    return nn.Sequential(*layers)
