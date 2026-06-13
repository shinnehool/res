"""PixelDiT-UNet — 基于 UNetModelSwin，将 Swin Transformer 替换为 PixelDiTBlock。

Scond 来自 DiT Path 语义通路，在每个 PixelDiTBlock 中通过 AdaLN 注入。
LR 空间特征由 UNet encoder 自身处理 concat(lq, x_t) 提供。
"""

import math
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from .basic_ops import (
    linear,
    conv_nd,
    avg_pool_nd,
    zero_module,
    normalization,
    timestep_embedding,
)
from .pixel_dit_block import PixelDiTBlock


class TimestepBlock(nn.Module):
    __metaclass__ = type  # dummy to allow isinstance check below

    def forward(self, x, emb):
        raise NotImplementedError


class TimestepEmbedSequential(nn.Sequential):
    """Sequential variant that passes emb/TimestepBlock, s_cond/PixelDiTBlock."""

    def forward(self, x, emb, s_cond=None):
        for layer in self:
            if isinstance(layer, PixelDiTBlock):
                x = layer(x, s_cond)
            elif isinstance(layer, ResBlock):
                x = layer(x, emb, s_cond)
            elif isinstance(layer, (Downsample, Upsample, nn.Conv2d,
                                    nn.GroupNorm, nn.LayerNorm,
                                    nn.SiLU, nn.GELU, nn.Identity)):
                x = layer(x)
            else:
                try:
                    x = layer(x, emb)
                except TypeError:
                    x = layer(x)
        return x


class Upsample(nn.Module):
    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        if use_conv:
            self.conv = conv_nd(dims, self.channels, self.out_channels, 3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        stride = 2
        if use_conv:
            self.op = conv_nd(dims, self.channels, self.out_channels, 3, stride=stride, padding=1)
        else:
            self.op = avg_pool_nd(dims, kernel_size=stride, stride=stride)

    def forward(self, x):
        return self.op(x)


class ResBlock(TimestepBlock):
    """残差 block，支持时间 embedding + 可选 s_cond 轻量调制。

    s_cond 调制: pool(global mean) → Linear → per-channel shift-add。
    仅 192*C 参数，比 PixelDiTBlock 的 AdaLN 轻 ~100×。
    """

    def __init__(self, channels, emb_channels, dropout, out_channels=None,
                 use_conv=False, use_scale_shift_norm=False, dims=2,
                 up=False, down=False, s_cond_dim: int | None = None):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )

        self.updown = up or down
        if up:
            self.h_upd = Upsample(channels, False, dims)
            self.x_upd = Upsample(channels, False, dims)
        elif down:
            self.h_upd = Downsample(channels, False, dims)
            self.x_upd = Downsample(channels, False, dims)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(emb_channels,
                   2 * self.out_channels if use_scale_shift_norm else self.out_channels),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)),
        )

        # 轻量 s_cond 投影: global mean pool → Linear → per-channel shift-add
        if s_cond_dim is not None:
            self.s_cond_proj = nn.Sequential(
                nn.Linear(s_cond_dim, self.out_channels),
                nn.SiLU(),
            )
        else:
            self.s_cond_proj = None

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 3, padding=1)
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def forward(self, x, emb, s_cond: th.Tensor | None = None):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)
        # 轻量 s_cond 调制: pool → project → per-channel shift
        if self.s_cond_proj is not None and s_cond is not None:
            s_pool = s_cond.mean(dim=1)                     # (B, L_s, D) → (B, D)
            s_mod = self.s_cond_proj(s_pool)                # (B, C_out)
            while len(s_mod.shape) < len(h.shape):
                s_mod = s_mod[..., None]
            h = h + s_mod
        return self.skip_connection(x) + h


class UNetModelPixelDiT(nn.Module):
    """PixelDiT-UNet — ResBlock + PixelDiTBlock(Scond AdaLN) + LR feat injection。

    Scond 来自 DiT Path，在每个 PixelDiTBlock 中通过 per-channel AdaLN 注入。
    lr_feats 来自 LR Encoder (原始 64² LR → 多尺度)，在 Encoder 对应分辨率 add 注入。
    """

    def __init__(
        self, image_size, in_channels, model_channels, out_channels,
        num_res_blocks, attention_resolutions,
        dropout=0, channel_mult=(1, 2, 4, 4),
        conv_resample=True, dims=2, use_fp16=False,
        use_scale_shift_norm=False, resblock_updown=False,
        cond_lq=True, cond_mask=False, lq_size=256,
        s_cond_dim=256, compact_dim=256,
        wfno_modes=12, wfno_alpha=0.7,
        attn_hidden_mult=2, gfm_hidden_mult=1,
        use_checkpoint=False,
        lr_enc_channels=(48, 96, 128),
        mlp_expansion=4,
    ):
        super().__init__()
        self.mlp_expansion = mlp_expansion

        if isinstance(num_res_blocks, int):
            num_res_blocks = [num_res_blocks] * len(channel_mult)
        self.image_size = image_size
        self.model_channels = model_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.use_checkpoint = use_checkpoint

        self.dtype = th.float16 if use_fp16 else th.float32
        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        # LR 条件特征提取（lq_size == image_size 时使用 Identity）
        if cond_lq and lq_size == image_size:
            self.feature_extractor = nn.Identity()
            base_chn = 1 if cond_mask else 1
        else:
            feature_extractor = []
            feature_chn = 1 if cond_mask else 3
            base_chn = 16
            for _ in range(int(math.log(lq_size / image_size) / math.log(2))):
                feature_extractor.append(nn.Conv2d(feature_chn, base_chn, 3, 1, 1))
                feature_extractor.append(nn.SiLU())
                feature_extractor.append(Downsample(base_chn, True, out_channels=base_chn * 2))
                base_chn *= 2
                feature_chn = base_chn
            self.feature_extractor = nn.Sequential(*feature_extractor)

        ch = input_ch = int(channel_mult[0] * model_channels)
        in_channels_total = in_channels + base_chn

        # ── Encoder ──
        self.input_blocks = nn.ModuleList(
            [TimestepEmbedSequential(conv_nd(dims, in_channels_total, ch, 3, padding=1))]
        )
        input_block_chans = [ch]
        ds = image_size
        _cpr_map = {256: 16, 128: 8, 64: 4, 32: 2, 16: 2}

        for level, mult in enumerate(channel_mult):
            for jj in range(num_res_blocks[level]):
                layers = [
                    ResBlock(ch, time_embed_dim, dropout,
                             out_channels=int(mult * model_channels),
                             dims=dims, use_scale_shift_norm=use_scale_shift_norm,
                             s_cond_dim=s_cond_dim)
                ]
                ch = int(mult * model_channels)
                if ds in attention_resolutions and jj == 0:
                    layers.append(
                        PixelDiTBlock(ch=ch, s_cond_dim=s_cond_dim,
                                      compact_dim=compact_dim,
                                      compaction_ratio=_cpr_map.get(ds, 0),
                                      wfno_modes=wfno_modes, wfno_alpha=wfno_alpha,
                                      attn_hidden_mult=attn_hidden_mult,
                                      gfm_hidden_mult=gfm_hidden_mult,
                                      mlp_expansion=self.mlp_expansion))
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                input_block_chans.append(ch)

            if level != len(channel_mult) - 1:
                out_ch = ch
                ds_block = ResBlock(ch, time_embed_dim, dropout, out_channels=out_ch,
                                    dims=dims, use_scale_shift_norm=use_scale_shift_norm,
                                    down=True, s_cond_dim=s_cond_dim) if resblock_updown else \
                           Downsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                self.input_blocks.append(TimestepEmbedSequential(ds_block))
                ch = out_ch
                input_block_chans.append(ch)
                ds //= 2

        # ── Bottleneck ──
        self.middle_block = TimestepEmbedSequential(
            ResBlock(ch, time_embed_dim, dropout, dims=dims,
                     use_scale_shift_norm=use_scale_shift_norm,
                     s_cond_dim=s_cond_dim),
            PixelDiTBlock(ch=ch, s_cond_dim=s_cond_dim, compact_dim=compact_dim,
                          compaction_ratio=_cpr_map.get(ds, 0),
                          wfno_modes=wfno_modes, wfno_alpha=wfno_alpha,
                          attn_hidden_mult=attn_hidden_mult,
                          gfm_hidden_mult=gfm_hidden_mult,
                          mlp_expansion=self.mlp_expansion),
            ResBlock(ch, time_embed_dim, dropout, dims=dims,
                     use_scale_shift_norm=use_scale_shift_norm,
                     s_cond_dim=s_cond_dim),
        )

        # ── Decoder ──
        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks[level] + 1):
                ich = input_block_chans.pop()
                layers = [
                    ResBlock(ch + ich, time_embed_dim, dropout,
                             out_channels=int(model_channels * mult),
                             dims=dims, use_scale_shift_norm=use_scale_shift_norm)
                ]
                ch = int(model_channels * mult)
                if ds in attention_resolutions and i == 0:
                    layers.append(
                        PixelDiTBlock(ch=ch, s_cond_dim=s_cond_dim,
                                      compact_dim=compact_dim,
                                      compaction_ratio=_cpr_map.get(ds, 0),
                                      wfno_modes=wfno_modes, wfno_alpha=wfno_alpha,
                                      attn_hidden_mult=attn_hidden_mult,
                                      gfm_hidden_mult=gfm_hidden_mult,
                                      mlp_expansion=self.mlp_expansion))
                if level and i == num_res_blocks[level]:
                    out_ch = ch
                    us_block = ResBlock(ch, time_embed_dim, dropout, out_channels=out_ch,
                                        dims=dims, use_scale_shift_norm=use_scale_shift_norm,
                                        up=True, s_cond_dim=s_cond_dim) if resblock_updown else \
                               Upsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                    layers.append(us_block)
                    ds *= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))

        # Zero-init：residual 模式下初始输出 0 → x_0 = y - 0 = bicubic 基线
        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            conv_nd(dims, input_ch, out_channels, 3, padding=1),
        )
        nn.init.constant_(self.out[-1].weight, 0)
        nn.init.constant_(self.out[-1].bias, 0)

        # ── LR feat 注入投影：将 LR Encoder 通道映射到 UNet 各层 ──
        ch_feat_fine = lr_enc_channels[2]   # feat_256 → 256² 层
        ch_feat_mid = lr_enc_channels[1]    # feat_128 → 128² 层
        ch_feat_coarse = lr_enc_channels[0]  # feat_64 → 64² 层
        ch_unet_0 = int(channel_mult[0] * model_channels)  # 256²
        ch_unet_1 = int(channel_mult[1] * model_channels)  # 128²
        ch_unet_2 = int(channel_mult[2] * model_channels)  # 64²
        self.inj_proj_256 = nn.Conv2d(ch_feat_fine, ch_unet_0, 1) if ch_feat_fine != ch_unet_0 else nn.Identity()
        self.inj_proj_128 = nn.Conv2d(ch_feat_mid, ch_unet_1, 1) if ch_feat_mid != ch_unet_1 else nn.Identity()
        self.inj_proj_64 = nn.Conv2d(ch_feat_coarse, ch_unet_2, 1) if ch_feat_coarse != ch_unet_2 else nn.Identity()

    def forward(self, x, timesteps, lq=None, mask=None, s_cond=None,
                lr_feats=None, **_kwargs):
        """
        Args:
            x: [N x C x H x W] — 噪声输入
            timesteps: 1-D batch of timesteps
            lq: [N x C x H x W] — bicubic 上采样的 LR 条件图像
            s_cond: [N x L_s x D_s] — DiT Path 语义条件 tokens
            lr_feats: [feat_256, feat_128, feat_64] — LR Encoder 多尺度特征
                      从原始 64² LR 提取，注入 Encoder 对应分辨率层
        """
        hs = []
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))
        emb = emb.type(self.dtype)

        if lq is not None:
            if mask is not None:
                lq = th.cat([lq, mask], dim=1)
            lq = self.feature_extractor(lq.type(self.dtype))
            x = th.cat([x, lq], dim=1)

        h = x.type(self.dtype)

        # LR feat 按分辨率索引: {256: feat_256, 128: feat_128, 64: feat_64}
        _feat_by_res = {}
        if lr_feats is not None and len(lr_feats) == 3:
            _feat_by_res = {256: lr_feats[0], 128: lr_feats[1], 64: lr_feats[2]}
        _proj_by_res = {256: self.inj_proj_256, 128: self.inj_proj_128,
                        64: self.inj_proj_64}
        current_res = self.image_size
        seen = set()

        for module in self.input_blocks:
            was_ds = _is_downsample(module)

            h = module(h, emb, s_cond)
            hs.append(h)

            if was_ds:
                current_res //= 2
                continue  # Downsample 后不注入，等下一个 ResBlock 处理完

            # 每个分辨率首次遇到时，在第一个非下采样 block 之后注入
            if current_res not in seen:
                seen.add(current_res)
                if current_res in _feat_by_res and _feat_by_res[current_res] is not None:
                    feat = _feat_by_res[current_res]
                    if feat.shape[-1] != current_res:
                        feat = F.interpolate(feat, size=(current_res, current_res),
                                             mode='bicubic')
                    feat_proj = _proj_by_res[current_res](feat.type(h.dtype))
                    h = h + feat_proj
                    _feat_by_res[current_res] = None

        h = self.middle_block(h, emb, s_cond)

        for module in self.output_blocks:
            h = th.cat([h, hs.pop()], dim=1)
            h = module(h, emb, s_cond)

        h = h.type(x.dtype)
        return self.out(h)


def _is_downsample(module: nn.Module) -> bool:
    """检查模块是否包含下采样。"""
    if isinstance(module, Downsample):
        return True
    if isinstance(module, TimestepEmbedSequential):
        for layer in module:
            if isinstance(layer, (Downsample,)):
                return True
            if isinstance(layer, ResBlock) and layer.updown:
                # ResBlock with down=True has h_upd as Downsample
                if isinstance(layer.h_upd, Downsample):
                    return True
    return False
