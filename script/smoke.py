"""Smoke 测试 — 小模型 + 少数据快速验证训练/推理通路。

用法:
    python smoke.py
    python smoke.py --config config/config.yaml
"""

import sys
import os
import argparse
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch.utils.data import DataLoader, Subset

from config.config_loader import load_config
from datasets.load_png import PNGDataset
from build import Model
from networks.losses import freq_loss as _freq_loss, grad_loss as _grad_loss
import torch.nn.functional as F

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="PixelDiT-SRDiff Smoke 测试")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config, smoke=True)
    train_cfg = config["training"]
    model_cfg = config["model"]
    diff_cfg = config["diffusion"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"设备: {device}")
    logger.info(f"Smoke: MC={model_cfg['model_channels']} "
                f"DiT={model_cfg['dit_n_layers']}x{model_cfg['dit_hidden_dim']} "
                f"Steps={diff_cfg['steps']}")

    root = Path(__file__).resolve().parent

    # 输出目录解析为绝对路径并回写 config
    out_dir = str(root / train_cfg["out_dir"])
    train_cfg["out_dir"] = out_dir
    os.makedirs(out_dir, exist_ok=True)

    # ---- 数据: 前 6 张训练，第 7 张验证（均来自训练集，验证过拟合能力） ----
    train_dir = root / train_cfg["train_dir"]
    full_ds = PNGDataset(root_dir=str(train_dir))
    n_total = len(full_ds)
    if n_total < 7:
        logger.error(f"训练集只有 {n_total} 张，需要至少 7 张")
        return

    train_ds = Subset(full_ds, list(range(6)))
    val_ds = Subset(full_ds, [6])   # 第 7 张，模型见过（验证过拟合）

    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True,
                              num_workers=1, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    logger.info(f"训练: 6 张 | 验证: 1 张 (过拟合检查) | Epochs: {train_cfg['epochs']}")

    # ---- 模型 ----
    model = Model(config, device, data_loader=train_loader,
                  test_data_loader=val_loader)
    model.train(epochs=train_cfg["epochs"], val_dataloader=val_loader)


if __name__ == "__main__":
    main()
