import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import os
from PIL import Image
from natsort import natsorted
import numpy as np


class PNGDataset(Dataset):
    """Load paired HR/LR PNG images from hr/ and lr/ subdirectories."""

    def __init__(self, root_dir: str, hr_size=256, to_test=False):
        # 兼容大小写：优先小写 hr/lr，不存在则用大写 HR/LR
        hr_dir_lower = os.path.join(root_dir, 'hr')
        lr_dir_lower = os.path.join(root_dir, 'lr')
        hr_dir_upper = os.path.join(root_dir, 'HR')
        lr_dir_upper = os.path.join(root_dir, 'LR')
        self.hr_dir = hr_dir_lower if os.path.isdir(hr_dir_lower) else hr_dir_upper
        self.lr_dir = lr_dir_lower if os.path.isdir(lr_dir_lower) else lr_dir_upper
        self.hr_size = hr_size

        fnames = os.listdir(self.hr_dir)
        if to_test:
            fnames = natsorted(fnames)
        self.fnames = [f for f in fnames if f.endswith('.png')]

    def __len__(self):
        return len(self.fnames)

    @staticmethod
    def miniMax(X, max_value=1., min_value=-1.0):
        X_std = (X - X.min()) / (X.max() - X.min() + 1e-8)
        return X_std * (max_value - min_value) + min_value

    def __getitem__(self, idx):
        hr_path = os.path.join(self.hr_dir, self.fnames[idx])
        lr_path = os.path.join(self.lr_dir, self.fnames[idx])

        img_hr = np.array(Image.open(hr_path), dtype=np.float32)
        img_lr = np.array(Image.open(lr_path), dtype=np.float32)

        img_hr = torch.from_numpy(img_hr)
        img_lr = torch.from_numpy(img_lr)

        # Resize HR to target size (handle non-uniform original sizes like 240x240)
        img_hr = img_hr[None, None, ...]  # (1, 1, H_hr, W_hr)
        img_hr = F.interpolate(img_hr, size=(self.hr_size, self.hr_size), mode='bicubic')
        img_hr = img_hr[0, 0]  # (H, W)

        # 保存原始 LR（上采样前，用于 DiT Path + LR Encoder）
        img_lr_orig = img_lr.clone()

        # Upsample LR to HR size using bicubic interpolation
        img_lr = img_lr[None, None, ...]  # (1, 1, H_lr, W_lr)
        img_lr = F.interpolate(img_lr, size=(self.hr_size, self.hr_size), mode='bicubic')
        img_lr = img_lr[0, 0]  # (H, W)

        # ── 独立归一化：HR 和 LR 各自用自身 min/max 映射到 [-1, 1] ──
        # 防止 LR 范围偏窄导致 HR 极端值被 clamp 裁掉（医学纹理恰在极端值）
        def _norm_to_11(x):
            x_min = x.min()
            x_max = x.max()
            return ((x - x_min) / (x_max - x_min + 1e-8)) * 2.0 - 1.0

        img_hr = _norm_to_11(img_hr)[None, ...]
        img_lr = _norm_to_11(img_lr)[None, ...]
        img_lr_orig = _norm_to_11(img_lr_orig)
        img_lr_orig = img_lr_orig[None, ...]

        return {'hq': img_hr, 'lq': img_lr, 'lr_orig': img_lr_orig}
