"""从 YAML 加载配置，支持 smoke 模式覆盖。"""

import yaml
from pathlib import Path
from typing import Any


def load_config(config_path: str = "config/config.yaml",
                smoke: bool = False) -> dict[str, Any]:
    """加载配置。若 smoke=True，用 smoke 字段递归覆盖主配置。

    Args:
        config_path: YAML 配置文件路径
        smoke: 是否使用 smoke 配置覆盖
    Returns:
        嵌套 dict 配置
    """
    root = Path(__file__).resolve().parent.parent
    full_path = root / config_path
    if not full_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {full_path}")

    with open(full_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if smoke:
        smoke_cfg = cfg.get("smoke", {})
        for section in ("model", "diffusion", "training"):
            if section in smoke_cfg:
                _deep_update(cfg[section], smoke_cfg[section])

    return cfg


def _deep_update(base: dict, override: dict) -> None:
    """递归合并 override 到 base（原地修改）。"""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_update(base[key], value)
        else:
            base[key] = value


def flatten_config(config: dict) -> dict[str, Any]:
    """将嵌套配置展平为 argparse.Namespace 风格的 flat dict。"""
    flat = {}
    for section in ("model", "diffusion", "inference", "training"):  # training 最后 → 最高优先级
        if section in config:
            flat.update(config[section])
    return flat


class ConfigNamespace:
    """将 dict 包装成类似 argparse.Namespace 的对象，兼容 build.py 的 self.flags.xxx。"""

    def __init__(self, config: dict):
        flat = flatten_config(config)
        for key, value in flat.items():
            setattr(self, key, value)

    def __getattr__(self, name):
        # 需要此方法以支持 getattr(f, 'x', default)
        raise AttributeError(name)

    def __repr__(self):
        items = {k: v for k, v in self.__dict__.items() if not k.startswith('_')}
        return f"ConfigNamespace({items})"
