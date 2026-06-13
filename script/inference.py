"""推理入口 — 对测试集执行 4× 超分推理。

所有模型/扩散参数从 config/config.yaml 读取，与训练保持一致。

用法:
    python inference.py
    python inference.py --checkpoint ../out_dir --input ../test --output ../results
"""

import sys
import argparse
import logging
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader

from config.config_loader import load_config
from datasets.load_png import PNGDataset
from build import Model
import utils

logger = logging.getLogger('Res-SRDiff')


def main():
    parser = argparse.ArgumentParser(description="PixelDiT-SRDiff 推理")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="checkpoint 路径，默认用 config training.out_dir")
    parser.add_argument("--input", type=str, default=None,
                        help="测试数据目录，默认用 config training.test_dir")
    parser.add_argument("--output", type=str, default=None,
                        help="输出目录，默认用 config inference.out_dir")
    args = parser.parse_args()

    config = load_config(args.config)
    train_cfg = config["training"]
    infer_cfg = config["inference"]
    model_cfg = config["model"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(__file__).resolve().parent

    # 随机种子
    seed = train_cfg.get("seed", 123456)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')

    # 输出目录
    output_dir = str(root / (args.output or infer_cfg["out_dir"]))
    os.makedirs(output_dir, exist_ok=True)
    _setup_logging(output_dir)

    logger.info(f"设备: {device}")

    # ---- 数据 ----
    test_dir = str(root / (args.input or train_cfg["test_dir"]))
    logger.info(f"加载测试数据: {test_dir}")
    test_ds = PNGDataset(root_dir=test_dir, to_test=True)
    test_loader = DataLoader(
        test_ds, batch_size=infer_cfg["batch_size"], shuffle=False,
        num_workers=4, pin_memory=True, drop_last=True,
    )
    logger.info(f"测试集: {len(test_ds)} 张")

    # ---- 模型 ----
    logger.info("构建模型 + 加载权重...")
    model = Model(config, device, test_data_loader=test_loader)

    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_path = str(root / train_cfg["out_dir"])
    model.load_model_inference(path=checkpoint_path)

    logger.info(f"开始推理 → {output_dir}")
    model.inference_(out_dir=output_dir)
    logger.info(f"完成，结果: {output_dir}")


def _setup_logging(out_dir: str):
    log = logging.getLogger('Res-SRDiff')
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fh = logging.FileHandler(os.path.join(out_dir, 'inference.log'), encoding='utf-8')
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s',
                                      datefmt='%Y-%m-%d %H:%M:%S'))
    log.addHandler(fh)


if __name__ == "__main__":
    main()
