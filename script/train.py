"""训练入口 — PixelDiT-SRDiff 4× 医学图像超分。

所有参数通过 config/config.yaml 配置。

用法:
    python train.py                    # 自动续训（如有 latest checkpoint）
    python train.py --overwrite        # 清空重新训练
"""

import sys
import argparse
import logging
import os
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader, Subset

from config.config_loader import load_config
from datasets.load_png import PNGDataset
from build import Model
import utils

logger = logging.getLogger('Res-SRDiff')


def main():
    parser = argparse.ArgumentParser(description="PixelDiT-SRDiff 训练")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--overwrite", action="store_true", help="清空已有 checkpoint 重新训练")
    args = parser.parse_args()

    config = load_config(args.config)
    train_cfg = config["training"]
    diff_cfg = config["diffusion"]
    model_cfg = config["model"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(__file__).resolve().parent

    # 随机种子
    seed = train_cfg.get("seed", 123456)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')

    # 输出目录 — 解析为绝对路径并回写 config，避免 build.py 用相对路径
    out_dir = str(root / train_cfg["out_dir"])
    train_cfg["out_dir"] = out_dir
    os.makedirs(out_dir, exist_ok=True)

    # --overwrite 清空，否则自动续训
    latest_ckpt = os.path.join(out_dir, 'latest_content.pth')
    if args.overwrite and os.path.exists(latest_ckpt):
        logger.info("--overwrite: 清空已有 checkpoint")
        utils.clear_folder(out_dir)
    elif os.path.exists(latest_ckpt):
        logger.info(f"检测到 {latest_ckpt}，将自动续训")

    # 日志
    _setup_logging(out_dir)

    logger.info(f"设备: {device}")
    logger.info(f"Model: ch={model_cfg['model_channels']} "
                f"DiT={model_cfg['dit_n_layers']}x{model_cfg['dit_hidden_dim']} "
                f"Steps={diff_cfg['steps']}")

    # ---- 数据 ----
    logger.info("加载数据集...")
    train_dir = str(root / train_cfg["train_dir"])
    val_dir = str(root / train_cfg["val_dir"])

    train_ds = PNGDataset(root_dir=train_dir)
    val_ds = PNGDataset(root_dir=val_dir)

    # 从 val 随机抽 50 张做验证，降低 PSNR 方差
    random.seed(seed)
    n_val = min(50, len(val_ds))
    val_indices = random.sample(range(len(val_ds)), n_val)
    val_subset = Subset(val_ds, val_indices)

    train_loader = DataLoader(
        train_ds, batch_size=train_cfg["batch_size"], shuffle=True,
        num_workers=train_cfg["num_workers"],
        prefetch_factor=train_cfg["prefetch_factor"],
        pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_subset, batch_size=1, shuffle=False,
        num_workers=0, drop_last=False,
    )
    logger.info(f"训练: {len(train_ds)} 张 | 验证: {n_val} 张 | Epochs: {train_cfg['epochs']}")

    # ---- 模型 ----
    logger.info("构建模型...")
    model = Model(config, device, data_loader=train_loader,
                  test_data_loader=val_loader)
    model.train(epochs=train_cfg["epochs"], val_dataloader=val_loader)


def _setup_logging(out_dir: str):
    log = logging.getLogger('Res-SRDiff')
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fh = logging.FileHandler(os.path.join(out_dir, 'train.log'), encoding='utf-8')
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s',
                                      datefmt='%Y-%m-%d %H:%M:%S'))
    log.addHandler(fh)


if __name__ == "__main__":
    main()
