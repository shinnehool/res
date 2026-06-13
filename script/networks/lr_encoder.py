"""LR 多尺度空间编码器 — 3 阶段残差编码，输出 feat_64/feat_128/feat_256。

注入 UNet 对应分辨率层，提供多尺度 LR 结构信息。
"""

import torch as th
import torch.nn as nn
import torch.nn.functional as F


class ConvResBlock(nn.Module):
    """残差卷积块：Conv→GELU→Conv + skip。"""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x: th.Tensor) -> th.Tensor:
        return self.act(self.conv2(self.act(self.conv1(x))) + self.skip(x))


class LREncoder(nn.Module):
    """多尺度 LR 空间编码器。

    Args:
        in_channels: LR 输入通道数
        lr_size: LR 输入尺寸
        hr_size: HR 目标尺寸
        channels: [ch1, ch2, ch3] 三阶段输出通道
    """

    def __init__(self, in_channels: int = 1, lr_size: int = 64,
                 hr_size: int = 256,
                 channels: list | None = None):
        super().__init__()
        if channels is None:
            channels = [48, 96, 128]
        ch1, ch2, ch3 = channels
        self.channels = channels
        self.hr_size = hr_size

        # Stage 1: LR 原生尺寸 → ch1
        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels, ch1, 3, 1, 1),
            nn.GELU(),
            ConvResBlock(ch1, ch1),
            ConvResBlock(ch1, ch1),
        )

        # Stage 2: 2× up → ch2
        self.stage2 = nn.Sequential(
            ConvResBlock(ch1, ch2),
            ConvResBlock(ch2, ch2),
        )

        # Stage 3: 2× up → ch3
        self.stage3 = nn.Sequential(
            ConvResBlock(ch2, ch3),
            ConvResBlock(ch3, ch3),
        )

    def forward(self, lr: th.Tensor) -> list:
        """Returns: [feat_256, feat_128, feat_64]"""
        _, _, H, W = lr.shape

        feat_64 = self.stage1(lr)

        feat_128 = F.interpolate(feat_64, scale_factor=2, mode="bicubic")
        feat_128 = self.stage2(feat_128)

        feat_256 = F.interpolate(feat_128, size=(self.hr_size, self.hr_size),
                                 mode="bicubic")
        feat_256 = self.stage3(feat_256)

        return [feat_256, feat_128, feat_64]
