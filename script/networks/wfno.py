"""Weighted Fourier Neural Operator — 频域卷积 + Mode Rebalancing。

对 2D 空间特征图 (B, H, W, D) 进行频域卷积，Mode Rebalancing 加权强调高频模态。
"""

import torch as th
import torch.nn as nn
import torch.fft


class WFNO(nn.Module):
    """加权傅里叶神经算子。

    Args:
        hidden_dim: 特征维度 D
        modes: 保留的傅里叶模态数
        alpha: Mode Rebalancing 指数（默认 0.7）
    """

    def __init__(self, hidden_dim: int, modes: int = 12, alpha: float = 0.7):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.modes = modes
        self.alpha = alpha

        scale = 1.0 / (hidden_dim ** 0.5)
        self.W_freq_real = nn.Parameter(th.randn(modes, modes, hidden_dim) * scale)
        self.W_freq_imag = nn.Parameter(th.randn(modes, modes, hidden_dim) * scale)
        self.gamma = nn.Parameter(th.ones(1) * 0.1)

    def _get_mode_weights(self, h: int, w: int, device: th.device) -> th.Tensor:
        u_raw = th.arange(h, dtype=th.float32, device=device).unsqueeze(1)
        v = th.arange(w, dtype=th.float32, device=device).unsqueeze(0)
        u_freq = th.minimum(u_raw, h - u_raw)
        freq_mag = th.sqrt(u_freq ** 2 + v ** 2)
        weight = 1.0 + self.gamma * (freq_mag ** self.alpha)
        return weight.unsqueeze(-1)

    @staticmethod
    def _complex_mult(a_real, a_imag, b_real, b_imag):
        real = a_real * b_real - a_imag * b_imag
        imag = a_real * b_imag + a_imag * b_real
        return real, imag

    def forward(self, x: th.Tensor) -> th.Tensor:
        B, H, W, D = x.shape
        x_dtype = x.dtype

        x_freq = th.fft.rfft2(x.float(), dim=(1, 2))
        W_f = x_freq.shape[2]
        x_freq_real = x_freq.real
        x_freq_imag = x_freq.imag

        mode_weight = self._get_mode_weights(H, W_f, x.device)
        x_freq_real = x_freq_real * mode_weight
        x_freq_imag = x_freq_imag * mode_weight

        h_start = min(self.modes, H)
        w_start = min(self.modes, W_f)

        x_freq_real_trunc = x_freq_real[:, :h_start, :w_start, :]
        x_freq_imag_trunc = x_freq_imag[:, :h_start, :w_start, :]

        W_r = self.W_freq_real[:h_start, :w_start, :]
        W_i = self.W_freq_imag[:h_start, :w_start, :]

        out_real, out_imag = self._complex_mult(
            x_freq_real_trunc, x_freq_imag_trunc,
            W_r.unsqueeze(0), W_i.unsqueeze(0),
        )

        out_full_real = x_freq_real.clone()
        out_full_imag = x_freq_imag.clone()
        out_full_real[:, :h_start, :w_start, :] = out_real
        out_full_imag[:, :h_start, :w_start, :] = out_imag

        out_complex = th.complex(out_full_real, out_full_imag)
        out = th.fft.irfft2(out_complex, dim=(1, 2), s=(H, W))
        return out.to(dtype=x_dtype)
