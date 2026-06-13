import os
import pickle
from time import time
from tqdm import tqdm
import logging
import torch
import torch.nn.functional as F
import lpips
import torchvision.utils as vutils
import numpy as np

from networks.unet import UNetModelPixelDiT
from networks.dit_path import DiTPath
from networks.lr_encoder import LREncoder
from networks.losses import freq_loss, grad_loss
from networks.basic_ops import timestep_embedding
import torch.amp as amp
from contextlib import nullcontext
from diffusion.Gaussian_model import create_gaussian_diffusion
import torch.distributed as dist
from copy import deepcopy
from collections import OrderedDict
import h5py

from piq import vif_p, gmsd, psnr, ssim

logger = logging.getLogger('Res-SRDiff')


class Model(object):
    """PixelDiT-SRDiff 模型 — 训练 / 验证 / 推理。

    Args:
        config: 配置 dict (来自 config.yaml)
        device: torch device
        data_loader: 训练 DataLoader (推理时为 None)
        test_data_loader: 验证/测试 DataLoader
    """

    def __init__(self, config: dict, device, data_loader=None, test_data_loader=None):
        self.cfg = config
        self.device = device
        self.data_loader = data_loader
        self.test_data_loader = test_data_loader
        self.autoencoder = None
        self.state = {'epoch': 0, 'step': 0}

        self.setup_dist()
        self.flags = _make_flags(self.cfg)

        self.build_model()
        self.create_optim()

        # 训练模式下自动检测 latest checkpoint 续训
        if self.data_loader is not None:
            latest_ckpt = os.path.join(self.flags.out_dir, 'latest_content.pth')
            if os.path.exists(latest_ckpt):
                print(f"=> Auto-resume from {latest_ckpt}")
                checkpoint = torch.load(latest_ckpt, map_location=self.device, weights_only=False)
                self.init_epoch = checkpoint['epoch']
                self.best_val_psnr = checkpoint.get('best_val_psnr', 0.0)

                self.model.load_state_dict(checkpoint['model_state_dict'])
                torch.cuda.empty_cache()

                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                print(f"=> loaded checkpoint (epoch {checkpoint['epoch']}, best PSNR {self.best_val_psnr:.2f})")

                if self.rank == 0 and hasattr(self, 'ema_state'):
                    ema_ckpt_path = os.path.join(self.flags.out_dir, 'latest_ema.pth')
                    if os.path.exists(ema_ckpt_path):
                        print(f"=> Loaded EMA checkpoint from {str(ema_ckpt_path)}")
                        ema_ckpt = torch.load(ema_ckpt_path, map_location=f"cuda:{self.rank}", weights_only=False)
                        self._load_ema_state(self.ema_state, ema_ckpt)
                torch.cuda.empty_cache()

                if self.amp_scaler is not None:
                    if "amp_scaler" in checkpoint:
                        self.amp_scaler.load_state_dict(checkpoint["amp_scaler"])
                        if self.rank == 0:
                            print("Loading scaler from resumed state...")
            else:
                self.global_step, self.init_epoch = 0, 0
                self.best_val_psnr = 0.0
        else:
            self.global_step, self.init_epoch = 0, 0

        self.autoencoder = None

        params_diffusion = {
            'sf': self.flags.sf,
            'schedule_name': self.flags.schedule_name,
            'schedule_kwargs': self.flags.schedule_kwargs,
            'etas_end': self.flags.etas_end,
            'steps': self.flags.steps,
            'min_noise_level': self.flags.min_noise_level,
            'kappa': self.flags.kappa,
            'weighted_mse': self.flags.weighted_mse,
            'predict_type': self.flags.predict_type,
            'timestep_respacing': self.flags.timestep_respacing,
            'scale_factor': self.flags.scale_factor,
            'normalize_input': self.flags.normalize_input,
            'latent_flag': self.flags.latent_flag
        }
        self.base_diffusion = create_gaussian_diffusion(**params_diffusion)

        self.lpips_loss = self.creat_lpip_loss()

    def _load_ema_state(self, ema_state, ckpt):
        for key in ema_state.keys():
            if key not in ckpt and key.startswith('module'):
                ema_state[key] = deepcopy(ckpt[7:].detach().data)
            elif key not in ckpt and (not key.startswith('module')):
                ema_state[key] = deepcopy(ckpt['module.' + key].detach().data)
            else:
                ema_state[key] = deepcopy(ckpt[key].detach().data)

    def setup_dist(self):
        num_gpus = torch.cuda.device_count()
        self.num_gpus = num_gpus
        self.rank = 0

    def build_model(self):
        # ── DiT Path：LR 语义通路 ──
        self.dit_path = DiTPath(
            img_size=self.flags.lr_size if hasattr(self.flags, 'lr_size') else 64,
            patch_size=getattr(self.flags, 'dit_patch_size', 4),
            in_channels=self.flags.in_channels,
            hidden_dim=getattr(self.flags, 'dit_hidden_dim', 256),
            n_layers=getattr(self.flags, 'dit_n_layers', 4),
            time_embed_dim=getattr(self.flags, 'time_embed_dim', 256),
            wfno_modes=getattr(self.flags, 'wfno_modes', 12),
            wfno_alpha=getattr(self.flags, 'wfno_alpha', 0.7),
            gate_hidden_mult=getattr(self.flags, 'gate_hidden_mult', 1),
        ).to(self.device)

        # ── LR Encoder：多尺度空间特征 ──
        self.lr_encoder = LREncoder(
            in_channels=self.flags.in_channels,
            lr_size=getattr(self.flags, 'lr_size', 64),
            hr_size=self.flags.image_size,
            channels=getattr(self.flags, 'lr_enc_channels', [48, 96, 128]),
        ).to(self.device)

        # ── UNet (PixelDiT) ──
        model = UNetModelPixelDiT(
            image_size=self.flags.image_size,
            in_channels=self.flags.in_channels,
            model_channels=self.flags.model_channels,
            out_channels=self.flags.out_channels,
            num_res_blocks=self.flags.num_res_blocks,
            attention_resolutions=self.flags.attention_resolutions,
            channel_mult=getattr(self.flags, 'channel_mult', (1, 2, 4, 4)),
            lq_size=self.flags.image_size,
            s_cond_dim=getattr(self.flags, 'dit_hidden_dim', 256),
            compact_dim=getattr(self.flags, 'compact_dim', 256),
            wfno_modes=getattr(self.flags, 'wfno_modes', 12),
            wfno_alpha=getattr(self.flags, 'wfno_alpha', 0.7),
            attn_hidden_mult=getattr(self.flags, 'attn_hidden_mult', 2),
            gfm_hidden_mult=getattr(self.flags, 'gate_hidden_mult', 1),
            mlp_expansion=getattr(self.flags, 'mlp_expansion', 4),
            lr_enc_channels=tuple(getattr(self.flags, 'lr_enc_channels', [48, 96, 128])),
        )
        model.to(self.device)
        self.model = model

        if self.rank == 0 and self.flags.ema_rate is not None:
            self.ema_model = deepcopy(model).to(self.device)
            self.ema_state = OrderedDict(
                {key: deepcopy(value.data).float() for key, value in self.model.state_dict().items()}
            )
            # 同时追踪 DiT Path + LR Encoder
            for name, param in self.dit_path.named_parameters():
                self.ema_state[f'dit_path.{name}'] = param.data.clone().float()
            for name, param in self.lr_encoder.named_parameters():
                self.ema_state[f'lr_encoder.{name}'] = param.data.clone().float()
            self.ema_ignore_keys = [x for x in self.ema_state.keys()
                                    if ('running_' in x or 'num_batches_tracked' in x)]
        else:
            print("EMA is not used, as ema_rate is not defined.")

        self.print_model_info()

    def print_model_info(self):
        if self.rank == 0:
            unet_params = sum(p.numel() for p in self.model.parameters())
            dit_params = sum(p.numel() for p in self.dit_path.parameters())
            lrenc_params = sum(p.numel() for p in self.lr_encoder.parameters())
            total = (unet_params + dit_params + lrenc_params) / 1e6
            msg = (f"Params: UNet={unet_params/1e6:.1f}M "
                   f"DiT={dit_params/1e6:.1f}M LREnc={lrenc_params/1e6:.1f}M "
                   f"Total={total:.1f}M")
            logger.info(msg)
            print(msg)

    def create_optim(self):
        params = (list(self.model.parameters()) +
                  list(self.dit_path.parameters()) +
                  list(self.lr_encoder.parameters()))
        self.optimizer = torch.optim.RAdam(params, lr=self.flags.lr,
                                           betas=self.flags.betas_G,
                                           weight_decay=self.flags.weight_decay)
        self.amp_scaler = amp.GradScaler('cuda') if self.flags.use_amp else None

        # LR scheduler: cosine + warmup (仅训练时需要)
        if self.data_loader is not None:
            warmup = getattr(self.flags, 'warmup_iterations', 1000)
            lr_min = getattr(self.flags, 'lr_min', self.flags.lr * 0.4)
            total_epochs = getattr(self.flags, 'epochs', 100)
            steps_per_epoch = len(self.data_loader)
            total_steps = total_epochs * steps_per_epoch
            self.warmup_steps = warmup
            self.lr_min = lr_min
            self.base_lr = self.flags.lr
            self.cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=total_steps - warmup, eta_min=lr_min)
            self.total_steps = total_steps

    def creat_lpip_loss(self):
        lpips_loss = lpips.LPIPS(net='alex', verbose=False).to(self.device)
        for params in lpips_loss.parameters():
            params.requires_grad_(False)
        lpips_loss.eval()
        return lpips_loss

    def train(self, epochs, val_dataloader=None):
        total_steps = len(self.data_loader) * epochs
        msg = f"Training started: {epochs} epochs, {len(self.data_loader)} steps/epoch, {total_steps} total steps"
        logger.info(msg)
        print(msg)

        total_loss = {'mse': [], 'lpip': [], 'freq': [], 'grad': [], 'l1': [],
                      'mse_sample': [], 'lpip_sample': [],
                      'train_time': [], 'valid_time': []}

        global_step = 0
        s_time_all = time()
        best_val_psnr = getattr(self, 'best_val_psnr', 0.0)

        # 捕获固定训练样本用于跟踪过拟合进度
        self._train_ref = []
        train_iter = iter(self.data_loader)
        for _ in range(min(2, len(self.data_loader))):
            try:
                batch = next(train_iter)
                self._train_ref.append({
                    k: v.to(self.device, dtype=torch.float)
                    for k, v in batch.items()
                })
            except StopIteration:
                break

        for epoch in range(self.init_epoch, epochs):
            loss_mse_running, loss_lpip_running = 0., 0.
            loss_freq_running, loss_grad_running = 0., 0.
            loss_l1_running = 0.
            self.current_epoch = epoch + 1
            self.model.train()
            self.dit_path.train()
            self.lr_encoder.train()
            loop = tqdm(self.data_loader, ascii=True, desc=f'Epoch [{epoch + 1}/{epochs}]',
                        ncols=100, unit='step')
            s_time_epoch = time()
            for _jj, data in enumerate(loop):
                s_time = time()
                hq = data['hq'].to(self.device, dtype=torch.float)
                lq = data['lq'].to(self.device, dtype=torch.float)
                actual_bs = hq.shape[0]

                # ── DiT Path + LR Encoder：用原始 LR (64²)，不是 bicubic 上采样的 lq ──
                lr_orig = data.get('lr_orig', lq).to(self.device, dtype=torch.float)
                # DiT Path + LR Encoder 需要固定 64×64 输入
                if lr_orig.shape[-1] != 64:
                    lr_orig = torch.nn.functional.interpolate(
                        lr_orig, size=(64, 64), mode='bicubic')

                t_zero = torch.zeros(actual_bs, device=self.device)
                t_emb_dit = timestep_embedding(t_zero,
                                               getattr(self.flags, 'time_embed_dim', 256))
                s_cond = self.dit_path(lr_orig, t_emb_dit)
                lr_feats = self.lr_encoder(lr_orig)

                # ── 步采样：线性递增权重，偏向高 t（困难步），缩小训练-推理分布差距 ──
                step_weights = torch.arange(
                    1, self.flags.steps + 1,
                    device=self.device, dtype=torch.float,
                )
                tt = torch.multinomial(step_weights, actual_bs, replacement=True)
                model_kwargs = {'lq': lq, 's_cond': s_cond, 'lr_feats': lr_feats} \
                    if self.flags.cond_lq else {'s_cond': s_cond, 'lr_feats': lr_feats}

                noise = torch.randn(size=hq.shape, device=self.device)

                compute_losses = self.base_diffusion.training_losses(
                    model=self.model, x_start=hq, y=lq, t=tt,
                    first_stage_model=self.autoencoder,
                    model_kwargs=model_kwargs, noise=noise,
                )
                if self.flags.num_gpus <= 1:
                    losses, z0_pred, z_t = self.backward_step(compute_losses, hq)
                else:
                    with self.model.no_sync():
                        losses, z0_pred, z_t = self.backward_step(compute_losses, hq)

                # 梯度裁剪（防 NaN / 训练不稳定）
                grad_clip = getattr(self.flags, 'grad_clip', 1.0)
                all_params = (list(self.model.parameters()) +
                              list(self.dit_path.parameters()) +
                              list(self.lr_encoder.parameters()))
                if self.flags.use_amp:
                    self.amp_scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(all_params, grad_clip)
                    self.amp_scaler.step(self.optimizer)
                    self.amp_scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(all_params, grad_clip)
                    self.optimizer.step()

                self.optimizer.zero_grad()
                self.update_ema_model()

                # LR scheduler: warmup → cosine
                if global_step < self.warmup_steps:
                    scale = (global_step + 1) / max(self.warmup_steps, 1)
                    for pg in self.optimizer.param_groups:
                        pg['lr'] = self.base_lr * scale
                elif global_step >= self.warmup_steps:
                    self.cosine_scheduler.step()

                with torch.no_grad():
                    mse_val = float(losses['mse'].mean())
                    lpips_val = float(losses['lpips'].mean())
                    freq_val = float(losses.get('freq', torch.zeros(1)).mean())
                    grad_val = float(losses.get('grad', torch.zeros(1)).mean())
                    l1_val = float(losses.get('l1_pixel', torch.zeros(1)).mean())
                    loop.set_postfix(
                        mse=f"{mse_val:.4f}", lpips=f"{lpips_val:.4f}",
                        freq=f"{freq_val:.4f}", grad=f"{grad_val:.4f}",
                        l1=f"{l1_val:.4f}",
                    )
                    loss_mse_running += mse_val
                    loss_lpip_running += lpips_val
                    loss_freq_running += freq_val
                    loss_grad_running += grad_val
                    loss_l1_running += l1_val
                    total_loss['mse_sample'].append(mse_val)
                    total_loss['lpip_sample'].append(lpips_val)
                    total_loss['train_time'].append(float(time() - s_time))

                global_step += 1

            avg_mse = loss_mse_running / max(len(self.data_loader), 1)
            avg_lpips = loss_lpip_running / max(len(self.data_loader), 1)
            avg_freq = loss_freq_running / max(len(self.data_loader), 1)
            avg_grad = loss_grad_running / max(len(self.data_loader), 1)
            avg_l1 = loss_l1_running / max(len(self.data_loader), 1)
            epoch_time = (time() - s_time_epoch) / 60
            msg = (f"Epoch [{epoch + 1}/{epochs}] MSE: {avg_mse:.4f}, "
                   f"LPIPS: {avg_lpips:.4f}, Freq: {avg_freq:.4f}, "
                   f"Grad: {avg_grad:.4f}, L1: {avg_l1:.4f}, "
                   f"Time: {epoch_time:.2f} min")
            logger.info(msg)
            tqdm.write(msg)

            with torch.no_grad():
                total_loss['mse'].append(avg_mse)
                total_loss['lpip'].append(avg_lpips)
                total_loss['freq'].append(avg_freq)
                total_loss['grad'].append(avg_grad)
                total_loss['l1'].append(avg_l1)

            # 按 val_interval 验证（EMA 权重仍在 model 上，先存 best 再恢复）
            val_interval = getattr(self.flags, 'val_interval', 1)
            if val_dataloader is not None and ((epoch + 1) % val_interval == 0 or epoch == epochs - 1):
                val_psnr = self.validation(val_dataloader, epoch_idx=epoch,
                                           train_ref=getattr(self, '_train_ref', None))
                if val_psnr > best_val_psnr:
                    best_val_psnr = val_psnr
                    self.best_val_psnr = best_val_psnr
                    self.save_to(path=self.flags.out_dir, name='best')
                    msg = f"=> New best Val PSNR: {best_val_psnr:.4f} dB, saved best model"
                    logger.info(msg)
                    tqdm.write(msg)

                # 恢复训练权重
                if hasattr(self, '_backup_state'):
                    self._restore_from_backup()
                self.model.train()
                self.dit_path.train()
                self.lr_encoder.train()

            self.save_to(path=self.flags.out_dir, name='latest')

        total_time = time() - s_time_all
        msg = f'Training finished. Total time: {total_time / 3600:.2f} hrs'
        logger.info(msg)
        print(msg)

        metrics_path = os.path.join(self.flags.out_dir, 'metrics_all.pkl')
        with open(metrics_path, 'wb') as file_all:
            pickle.dump(total_loss, file_all)
        logger.info(f"Metrics saved to {metrics_path}")

    def _apply_ema_to_model(self):
        """临时将 EMA 权重加载到 model / dit_path / lr_encoder。"""
        self._backup_state = {k: v.clone() for k, v in self.model.state_dict().items()}
        ema_state_dict = {}
        for k in self.ema_state:
            if k.startswith('dit_path.'):
                ema_state_dict.setdefault('dit_path', {})[k[9:]] = self.ema_state[k]
            elif k.startswith('lr_encoder.'):
                ema_state_dict.setdefault('lr_encoder', {})[k[11:]] = self.ema_state[k]
            else:
                ema_state_dict[k] = self.ema_state[k]
        self.model.load_state_dict(
            {k: ema_state_dict[k] for k in ema_state_dict if not k.startswith('dit_path') and not k.startswith('lr_encoder')},
            strict=False)
        if 'dit_path' in ema_state_dict:
            self.dit_path.load_state_dict(ema_state_dict['dit_path'], strict=False)
        if 'lr_encoder' in ema_state_dict:
            self.lr_encoder.load_state_dict(ema_state_dict['lr_encoder'], strict=False)

    def _restore_from_backup(self):
        """恢复被 EMA 替换前的原始权重。"""
        if hasattr(self, '_backup_state'):
            self.model.load_state_dict(self._backup_state, strict=False)
            del self._backup_state

    @torch.no_grad()
    def update_ema_model(self):
        if self.flags.num_gpus > 1:
            dist.barrier()
        if self.rank == 0:
            # 合并 UNet + DiT Path + LR Encoder 的 state dict
            source_state = {**self.model.state_dict()}
            for name, param in self.dit_path.named_parameters():
                source_state[f'dit_path.{name}'] = param.data
            for name, param in self.lr_encoder.named_parameters():
                source_state[f'lr_encoder.{name}'] = param.data

            rate = self.flags.ema_rate
            for key, value in self.ema_state.items():
                if key in self.ema_ignore_keys:
                    self.ema_state[key] = source_state.get(key, value)
                elif key in source_state:
                    self.ema_state[key].mul_(rate).add_(
                        source_state[key].detach().data, alpha=1 - rate)

    def backward_step(self, dif_loss_wrapper, micro_data, num_grad_accumulate=1):
        loss_coef = self.flags.loss_coef
        freq_weight = getattr(self.flags, 'freq_loss_weight', 0.3)
        grad_weight = getattr(self.flags, 'grad_loss_weight', 0.1)
        context = torch.amp.autocast('cuda') if self.flags.use_amp else nullcontext()
        with context:
            losses, z_t, z0_pred = dif_loss_wrapper
            x0_pred = z0_pred

            losses["lpips"] = self.lpips_loss(
                x0_pred.clamp(-1.0, 1.0).repeat(1, 3, 1, 1),
                micro_data.repeat(1, 3, 1, 1),
            ).to(x0_pred.dtype).view(-1)
            flag_nan = torch.any(torch.isnan(losses["lpips"]))
            if flag_nan:
                nan_count = torch.isnan(losses["lpips"]).sum().item()
                logger.warning(f"LPIPS NaN detected: {nan_count}/{losses['lpips'].numel()} elements, zeroing them")
                losses["lpips"] = torch.nan_to_num(losses["lpips"], nan=0.0)

            # freq + grad + pixel L1 losses
            losses["freq"] = freq_loss(x0_pred.float(), micro_data.float()).to(x0_pred.dtype)
            losses["grad"] = grad_loss(x0_pred, micro_data)
            # 直接在 x₀ 上加 L1，补充 MSE(residual) 的像素精度信号，对抗 PSNR 瓶颈
            l1_pixel_weight = getattr(self.flags, 'l1_pixel_weight', 1.0)
            losses["l1_pixel"] = F.l1_loss(x0_pred, micro_data, reduction='none').mean(
                dim=list(range(1, x0_pred.dim()))
            )

            losses["mse"] *= loss_coef[0]
            losses["lpips"] *= loss_coef[1]
            losses["freq"] *= freq_weight
            losses["grad"] *= grad_weight
            losses["l1_pixel"] *= l1_pixel_weight

            assert losses["mse"].shape == losses["lpips"].shape
            if flag_nan:
                losses["loss"] = losses["mse"] + losses["freq"] + losses["grad"] + losses["l1_pixel"]
            else:
                losses["loss"] = (losses["mse"] + losses["lpips"] +
                                  losses["freq"] + losses["grad"] + losses["l1_pixel"])
            loss = losses['loss'].mean() / num_grad_accumulate
        if self.amp_scaler is None:
            loss.backward()
        else:
            self.amp_scaler.scale(loss).backward()

        return losses, x0_pred, z_t

    def validation(self, val_dataloader, epoch_idx, train_ref=None):
        """每 epoch 验证 + 训练集过拟合检查。"""
        tqdm.write(f"\n--- Validation after epoch {epoch_idx + 1} ---")
        logger.info(f"Validation: epoch {epoch_idx + 1}")

        self.model.eval()
        self.dit_path.eval()
        self.lr_encoder.eval()

        # 验证用 EMA 平滑参数，消除 per-epoch 参数波动
        if hasattr(self, 'ema_state') and self.ema_state:
            self._apply_ema_to_model()

        out_dir = os.path.join(self.flags.out_dir, 'validations', f'epoch_{epoch_idx + 1:03d}')
        os.makedirs(out_dir, exist_ok=True)

        metrics = {'psnr_before': [], 'psnr_after': [], 'ssim_before': [], 'ssim_after': [],
                   'lpip_before': [], 'lpip_after': []}

        with torch.no_grad():
            for ii, data in enumerate(val_dataloader):
                im_lq = data['lq'].to(self.device, dtype=torch.float)
                im_gt = data['hq'].to(self.device, dtype=torch.float)
                im_lr = data.get('lr_orig', im_lq).to(self.device, dtype=torch.float)
                if im_lr.shape[-1] != 64:
                    im_lr = torch.nn.functional.interpolate(im_lr, size=(64, 64), mode='bicubic')

                t_zero = torch.zeros(im_lq.shape[0], device=self.device)
                t_emb_dit = timestep_embedding(t_zero,
                                               getattr(self.flags, 'time_embed_dim', 256))
                s_cond = self.dit_path(im_lr, t_emb_dit)
                lr_feats = self.lr_encoder(im_lr)
                model_kwargs = {'lq': im_lq, 's_cond': s_cond, 'lr_feats': lr_feats} \
                    if self.flags.cond_lq else {'s_cond': s_cond, 'lr_feats': lr_feats}

                result = self.base_diffusion.p_sample_loop(
                    y=im_lq, model=self.model,
                    first_stage_model=self.autoencoder,
                    noise=None, noise_repeat=False,
                    clip_denoised=True if self.autoencoder is None else False,
                    denoised_fn=None, model_kwargs=model_kwargs,
                    progress=False,
                )

                result_clamp = result.clamp(-1, 1)

                # 三联图: HQ | LQ | Pred — 各自独立 min-max 到 [0,1] 供公平视觉对比
                def _to_display(x):
                    x_min = x.min()
                    x_max = x.max()
                    return (x - x_min) / (x_max - x_min + 1e-8)

                viz_sample = torch.cat((
                    _to_display(im_gt),
                    _to_display(im_lq),
                    _to_display(result_clamp),
                ), dim=0)

                save_path = os.path.join(out_dir, f'sample_{ii + 1:02d}.png')
                vutils.save_image(viz_sample, save_path, nrow=im_gt.shape[0], normalize=False)

                # 计算指标 — 统一 *0.5+0.5 保证 PSNR 在标准 [0,1] 量程
                im_gt_01 = im_gt * 0.5 + 0.5
                im_lq_01 = im_lq * 0.5 + 0.5
                result_01 = result_clamp * 0.5 + 0.5

                metrics['psnr_before'].append(psnr(im_lq_01, im_gt_01, data_range=1.0).item())
                metrics['psnr_after'].append(psnr(result_01, im_gt_01, data_range=1.0).item())
                metrics['ssim_before'].append(ssim(im_lq_01, im_gt_01, data_range=1.0).item())
                metrics['ssim_after'].append(ssim(result_01, im_gt_01, data_range=1.0).item())
                metrics['lpip_before'].append(
                    self.lpips_loss(im_lq.repeat(1, 3, 1, 1), im_gt.repeat(1, 3, 1, 1)).sum().item())
                metrics['lpip_after'].append(
                    self.lpips_loss(result.repeat(1, 3, 1, 1), im_gt.repeat(1, 3, 1, 1)).sum().item())

                # 保存 h5
                with h5py.File(os.path.join(out_dir, f'sample_{ii + 1:02d}.h5'), 'w') as hf:
                    hf.create_dataset('hq', data=im_gt.cpu().numpy())
                    hf.create_dataset('lq', data=im_lq.cpu().numpy())
                    hf.create_dataset('pred_hq', data=result_clamp.cpu().numpy())

        avg_psnr_before = np.mean(metrics['psnr_before'])
        avg_psnr_after = np.mean(metrics['psnr_after'])
        avg_ssim_before = np.mean(metrics['ssim_before'])
        avg_ssim_after = np.mean(metrics['ssim_after'])
        avg_lpip_before = np.mean(metrics['lpip_before'])
        avg_lpip_after = np.mean(metrics['lpip_after'])

        # ── 训练集过拟合检查 ──
        tr_psnr_vals = []
        if train_ref:
            for batch in train_ref:
                im_lq_tr = batch['lq'].to(self.device, dtype=torch.float)
                im_gt_tr = batch['hq'].to(self.device, dtype=torch.float)
                im_lr_tr = batch.get('lr_orig', im_lq_tr).to(self.device, dtype=torch.float)
                if im_lr_tr.shape[-1] != 64:
                    im_lr_tr = F.interpolate(im_lr_tr, size=(64, 64), mode='bicubic')

                t_zero = torch.zeros(im_lq_tr.shape[0], device=self.device)
                t_emb_dit = timestep_embedding(t_zero,
                                               getattr(self.flags, 'time_embed_dim', 256))
                s_cond_tr = self.dit_path(im_lr_tr, t_emb_dit)
                lr_feats_tr = self.lr_encoder(im_lr_tr)
                mk_tr = {'lq': im_lq_tr, 's_cond': s_cond_tr, 'lr_feats': lr_feats_tr} \
                    if self.flags.cond_lq else {'s_cond': s_cond_tr, 'lr_feats': lr_feats_tr}

                result_tr = self.base_diffusion.p_sample_loop(
                    y=im_lq_tr, model=self.model,
                    first_stage_model=self.autoencoder,
                    noise=None, noise_repeat=False,
                    clip_denoised=True, model_kwargs=mk_tr,
                    progress=False,
                ).clamp(-1, 1)
                tr_psnr_vals.append(
                    psnr(result_tr * 0.5 + 0.5, im_gt_tr * 0.5 + 0.5, data_range=1.0).item())
            avg_tr_psnr = float(np.mean(tr_psnr_vals))
        else:
            avg_tr_psnr = None

        if avg_tr_psnr is not None:
            msg = (f"Tr PSNR: {avg_tr_psnr:.2f} dB | "
                   f"Val PSNR: {avg_psnr_before:.4f} → {avg_psnr_after:.4f} | "
                   f"SSIM: {avg_ssim_before:.4f} → {avg_ssim_after:.4f} | "
                   f"LPIPS: {avg_lpip_before:.4f} → {avg_lpip_after:.4f}")
        else:
            msg = (f"Val PSNR: {avg_psnr_before:.4f} → {avg_psnr_after:.4f} | "
                   f"SSIM: {avg_ssim_before:.4f} → {avg_ssim_after:.4f} | "
                   f"LPIPS: {avg_lpip_before:.4f} → {avg_lpip_after:.4f}")
        logger.info(msg)
        tqdm.write(msg + f"\nValidation images saved to {out_dir}")

        return avg_psnr_after

    @staticmethod
    def minimax_4d(X, min_value=0, max_value=1.0):
        _max_value = torch.amax(X, dim=(2, 3), keepdim=True)
        _min_value = torch.amin(X, dim=(2, 3), keepdim=True)
        X_std = (X - _min_value) / (_max_value - _min_value)
        return X_std * (max_value - min_value) + min_value

    def inference_(self, out_dir=None):
        batch_size = self.flags.test_batch_size
        if out_dir is None:
            out_dir = self.flags.out_dir_test

        total_samples = len(self.test_data_loader) * batch_size
        logger.info(f"Inference: {len(self.test_data_loader)} batches, ~{total_samples} samples")
        print(f"Inference: output dir = {out_dir}")

        self.model.eval()
        self.dit_path.eval()
        self.lr_encoder.eval()

        # 推理用 EMA 平滑参数
        if hasattr(self, 'ema_state') and self.ema_state:
            self._apply_ema_to_model()

        metrics = {'psnr_before': [], 'psnr_after': [], 'nmse_before': [], 'nmse_after': [],
                   'ssim_before': [], 'ssim_after': [], 'lpip_before': [], 'lpip_after': [],
                   'vif_before': [], 'vif_after': [], 'gmsd_before': [], 'gmsd_after': [],
                   'validation_time': []}

        with torch.no_grad():
            for ii, data in enumerate(tqdm(self.test_data_loader, desc='Inference', ascii=True, ncols=100)):
                im_lq = data['lq'].to(self.device, dtype=torch.float)
                im_gt = data['hq'].to(self.device, dtype=torch.float)
                im_lr = data.get('lr_orig', im_lq).to(self.device, dtype=torch.float)
                if im_lr.shape[-1] != 64:
                    im_lr = torch.nn.functional.interpolate(im_lr, size=(64, 64), mode='bicubic')

                t_zero = torch.zeros(im_lq.shape[0], device=self.device)
                t_emb_dit = timestep_embedding(t_zero,
                                               getattr(self.flags, 'time_embed_dim', 256))
                s_cond = self.dit_path(im_lr, t_emb_dit)
                lr_feats = self.lr_encoder(im_lr)
                model_kwargs = {'lq': im_lq, 's_cond': s_cond, 'lr_feats': lr_feats} \
                    if self.flags.cond_lq else {'s_cond': s_cond, 'lr_feats': lr_feats}

                s_time = time()
                results = self.base_diffusion.p_sample_loop(
                    y=im_lq, model=self.model,
                    first_stage_model=self.autoencoder,
                    noise=None, noise_repeat=False,
                    clip_denoised=True if self.autoencoder is None else False,
                    denoised_fn=None, model_kwargs=model_kwargs,
                    progress=False,
                )
                metrics['validation_time'].append(time() - s_time)

                with h5py.File(os.path.join(out_dir, f'samples_all_{ii + 1}.h5'), 'w') as hf:
                    hf.create_dataset('img_hr', data=self.to_int(im_gt))
                    hf.create_dataset('img_lq', data=self.to_int(im_lq))
                    hf.create_dataset('img_pred', data=self.to_int(results))

                results_ = results.clip(-1, 1) * .5 + .5
                im_lq_ = im_lq * .5 + .5
                im_gt_ = im_gt * .5 + .5

                metrics['psnr_before'].append(psnr(im_lq_, im_gt_, data_range=1.0).item())
                metrics['psnr_after'].append(psnr(results_, im_gt_, data_range=1.0).item())
                metrics['nmse_before'].append(self.compute_nmse(im_lq_, im_gt_).item())
                metrics['nmse_after'].append(self.compute_nmse(results_, im_gt_).item())
                metrics['ssim_before'].append(ssim(im_lq_, im_gt_, data_range=1.0).item())
                metrics['ssim_after'].append(ssim(results_, im_gt_, data_range=1.0).item())
                metrics['lpip_before'].append(
                    self.lpips_loss(im_lq.repeat(1, 3, 1, 1), im_gt.repeat(1, 3, 1, 1)).sum().item())
                metrics['lpip_after'].append(
                    self.lpips_loss(results.repeat(1, 3, 1, 1), im_gt.repeat(1, 3, 1, 1)).sum().item())
                metrics['vif_before'].append(vif_p(im_lq_, im_gt_, data_range=1.0).item())
                metrics['vif_after'].append(vif_p(results_, im_gt_, data_range=1.0).item())
                metrics['gmsd_before'].append(gmsd(im_lq_, im_gt_).item())
                metrics['gmsd_after'].append(gmsd(results_, im_gt_).item())

                viz_sample = torch.cat((
                    im_gt * 0.5 + 0.5, im_lq * 0.5 + 0.5,
                    results * 0.5 + 0.5, torch.abs(results - im_gt),
                ), dim=0)
                vutils.save_image(viz_sample, os.path.join(out_dir, f'samples_all_{ii + 1}.png'),
                                  nrow=batch_size, normalize=True)

        # 打印最终指标
        msg = (f"\n{'='*50}\nInference Results:\n"
               f"PSNR: {np.mean(metrics['psnr_before']):.4f} → {np.mean(metrics['psnr_after']):.4f}\n"
               f"SSIM: {np.mean(metrics['ssim_before']):.4f} → {np.mean(metrics['ssim_after']):.4f}\n"
               f"LPIPS: {np.mean(metrics['lpip_before']):.4f} → {np.mean(metrics['lpip_after']):.4f}\n"
               f"NMSE: {np.mean(metrics['nmse_before']):.4f} → {np.mean(metrics['nmse_after']):.4f}\n"
               f"GMSD: {np.mean(metrics['gmsd_before']):.4f} → {np.mean(metrics['gmsd_after']):.4f}\n"
               f"VIFp: {np.mean(metrics['vif_before']):.4f} → {np.mean(metrics['vif_after']):.4f}\n"
               f"Avg inference time: {np.mean(metrics['validation_time']):.4f} s\n{'='*50}")
        logger.info(msg)
        print(msg)

        metrics_path = os.path.join(out_dir, "qmetrics.pkl")
        with open(metrics_path, 'wb') as f:
            pickle.dump(metrics, f)
        logger.info(f"Metrics saved to {metrics_path}")

    def compute_nmse(self, dist, ref):
        return torch.sum((ref - dist) ** 2) / torch.sum(ref ** 2)

    def to_int(self, x):
        x = x.clip(-1, 1).detach().cpu().numpy() * 0.5 + 0.5
        x = x * 255.0
        return x.round().astype(np.uint8)

    def load_model_inference(self, path='', verbose=True):
        # 优先 best，其次 latest
        for prefix in ('best', 'latest'):
            ckpt = os.path.join(path, f'{prefix}_content.pth')
            if os.path.exists(ckpt):
                checkpoint_file = ckpt
                break
        else:
            raise FileNotFoundError(f"No checkpoint found in {path} (best_content.pth or latest_content.pth)")

        if verbose:
            print(f'\nLoading checkpoint from {checkpoint_file}')
        checkpoint = torch.load(checkpoint_file, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        torch.cuda.empty_cache()

        # 同时加载 EMA checkpoint
        for prefix in ('best', 'latest'):
            ema_path = os.path.join(path, f'{prefix}_ema.pth')
            if hasattr(self, 'ema_state') and os.path.exists(ema_path):
                ema_ckpt = torch.load(ema_path, map_location=self.device, weights_only=False)
                self._load_ema_state(self.ema_state, ema_ckpt)
                if verbose:
                    print(f"=> Loaded EMA from {ema_path}")
                break

    def save_to(self, path='', name='latest', verbose=True):
        content = {'epoch': self.current_epoch,
                   'config': self.cfg,
                   'model_state_dict': self.model.state_dict(),
                   'optimizer_state_dict': self.optimizer.state_dict(),
                   'best_val_psnr': getattr(self, 'best_val_psnr', 0.0),
                   }

        if verbose:
            logger.info(f'Saving model {name} (epoch {self.current_epoch}) ...')
        torch.save(self.model.state_dict(), os.path.join(path, f'{name}.pt'))
        if self.amp_scaler is not None:
            content['amp_scaler'] = self.amp_scaler.state_dict()
        torch.save(content, os.path.join(path, f'{name}_content.pth'))

        if hasattr(self, 'ema_state') and self.ema_state:
            torch.save(self.ema_state, os.path.join(path, f'{name}_ema.pth'))


def _make_flags(config: dict):
    """将嵌套 config dict 展平，返回类似 argparse.Namespace 的对象。"""
    flat = {}
    for section in ("model", "diffusion", "inference", "training"):  # training 最后 → 最高优先级
        if section in config:
            flat.update(config[section])
    ns = type('_Flags', (), {})()
    for k, v in flat.items():
        setattr(ns, k, v)
    return ns
