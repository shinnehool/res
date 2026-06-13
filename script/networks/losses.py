"""频域 + 梯度域损失函数。"""

import torch as th
import torch.nn.functional as F


def freq_loss(v_pred: th.Tensor, v_target: th.Tensor) -> th.Tensor:
    """频域 L1 损失 — FFT 实部+虚部 L1，强调高频一致性。
    norm="ortho" (1/√N) 使频域值与像素空间 L1 量级对齐。"""
    v_pred_f = th.fft.rfft2(v_pred.float(), dim=(-2, -1), norm="ortho")
    v_target_f = th.fft.rfft2(v_target.float(), dim=(-2, -1), norm="ortho")
    return (F.l1_loss(v_pred_f.real, v_target_f.real) +
            F.l1_loss(v_pred_f.imag, v_target_f.imag))


_SOBEL_KX: th.Tensor | None = None
_SOBEL_KY: th.Tensor | None = None


def grad_loss(v_pred: th.Tensor, v_target: th.Tensor) -> th.Tensor:
    """梯度域 L1 损失 — Sobel 算子，保持边缘锐度。"""
    global _SOBEL_KX, _SOBEL_KY

    if _SOBEL_KX is None or _SOBEL_KX.device != v_pred.device:
        _SOBEL_KX = th.tensor(
            [[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
            device=v_pred.device, dtype=v_pred.dtype,
        ).view(1, 1, 3, 3)
        _SOBEL_KY = th.tensor(
            [[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]],
            device=v_pred.device, dtype=v_pred.dtype,
        ).view(1, 1, 3, 3)

    B, C, H, W = v_pred.shape
    x = v_pred.reshape(B * C, 1, H, W)
    y = v_target.reshape(B * C, 1, H, W)

    gx_pred = F.conv2d(x, _SOBEL_KX, padding=1)
    gy_pred = F.conv2d(x, _SOBEL_KY, padding=1)
    gx_target = F.conv2d(y, _SOBEL_KX, padding=1)
    gy_target = F.conv2d(y, _SOBEL_KY, padding=1)

    return F.l1_loss(gx_pred, gx_target) + F.l1_loss(gy_pred, gy_target)
