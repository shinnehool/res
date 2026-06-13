"""
将 HR PNG 用 k-space 截断 (MRI 物理退化) 下采样为 LR。
模拟 MRI 缩短采集时间的真实物理过程: 少采高频 k-space 线 → 分辨率降低。

默认 256→64，支持自定义尺寸。
处理目录: t2extrct, test, val (可通过 --dirs 指定)
"""

import os
import sys
import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from tqdm import tqdm

# PyCharm 终端 UTF-8
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def downsample_png(
    src_path: str, dst_path: str, hr_size: int = 256, lr_size: int = 64
) -> None:
    """
    K-space 截断下采样 — 模拟 MRI 缩短采集时间。

    流程:
    1. Read PNG → numpy (H, W)
    2. 若尺寸 ≠ hr_size，Resize(SITK) 到 hr_size
    3. FFT2 → shift → 保留中心 lr_size×lr_size 的 k-space → ifftshift → IFFT2
    4. 取幅值 → scale 到 [0, 255] uint8 → Write PNG

    原理:
    - 全 k-space (256²) = 完整分辨率，包含所有空间频率
    - 截取中心 k-space (64²) = 丢弃高频 = 模拟减少了相位编码线数
    - IFFT 后直接得到低分辨率图像，无需显式平滑/下采样
    """
    img_sitk: sitk.Image = sitk.ReadImage(src_path)
    orig_w, orig_h = img_sitk.GetSize()

    # Step 1: 统一到目标 HR 尺寸（保持 SimpleITK 读取的 spacing 一致性）
    if orig_w != hr_size or orig_h != hr_size:
        if orig_w != orig_h:
            # 非正方形：先 resize
            ratio = hr_size / orig_w
            new_spacing = tuple(s / ratio for s in img_sitk.GetSpacing())
        else:
            ratio = hr_size / orig_w
            new_spacing = tuple(s * (orig_w / hr_size) for s in img_sitk.GetSpacing())
        img_sitk = sitk.Resample(
            image1=img_sitk,
            size=(hr_size, hr_size),
            transform=sitk.Transform(),
            interpolator=sitk.sitkLinear,
            outputOrigin=img_sitk.GetOrigin(),
            outputSpacing=new_spacing,
            outputDirection=img_sitk.GetDirection(),
            defaultPixelValue=0.0,
            outputPixelType=img_sitk.GetPixelID(),
        )

    img_np: np.ndarray = sitk.GetArrayViewFromImage(img_sitk).astype(np.float64)

    # Step 2: k-space 截断
    kspace: np.ndarray = np.fft.fftshift(np.fft.fft2(img_np))
    center_h, center_w = kspace.shape[0] // 2, kspace.shape[1] // 2
    half_lr = lr_size // 2
    kspace_cropped: np.ndarray = kspace[
        center_h - half_lr:center_h + half_lr,
        center_w - half_lr:center_w + half_lr,
    ]

    # Step 3: IFFT → LR
    lr_complex: np.ndarray = np.fft.ifft2(np.fft.ifftshift(kspace_cropped))
    lr_np: np.ndarray = np.abs(lr_complex)

    # Step 4: scale 到 [0, 255] 写 PNG
    lr_min, lr_max = lr_np.min(), lr_np.max()
    if lr_max > lr_min:
        lr_np = (lr_np - lr_min) / (lr_max - lr_min) * 255.0
    lr_u8: np.ndarray = lr_np.clip(0, 255).astype(np.uint8)

    lr_sitk: sitk.Image = sitk.GetImageFromArray(lr_u8)
    lr_sitk.SetSpacing(tuple(s * (hr_size / lr_size) for s in img_sitk.GetSpacing()))
    lr_sitk.SetOrigin(img_sitk.GetOrigin())
    lr_sitk.SetDirection(img_sitk.GetDirection())

    sitk.WriteImage(lr_sitk, dst_path)


def process_directory(
    root_dir: str, hr_size: int = 256, lr_size: int = 64
) -> tuple[int, int]:
    """处理单个目录: HR/*.png → LR/*.png，返回 (成功数, 失败数)。"""
    hr_dir = os.path.join(root_dir, "HR")
    lr_dir = os.path.join(root_dir, "LR")

    if not os.path.isdir(hr_dir):
        print(f"[跳过] {root_dir} - HR/ 不存在")
        return 0, 0

    os.makedirs(lr_dir, exist_ok=True)

    fnames = sorted(f for f in os.listdir(hr_dir) if f.lower().endswith(".png"))
    if not fnames:
        print(f"[跳过] {root_dir} - HR/ 为空")
        return 0, 0

    n_ok, n_fail = 0, 0
    print(f"\n[处理] {Path(root_dir).name}/  ({len(fnames)} 张, {hr_size}² → k-space crop → {lr_size}²)")
    for fname in tqdm(fnames, desc=f"  {Path(root_dir).name}", unit="img"):
        src = os.path.join(hr_dir, fname)
        dst = os.path.join(lr_dir, fname)
        try:
            downsample_png(src, dst, hr_size=hr_size, lr_size=lr_size)
            n_ok += 1
        except Exception as e:
            n_fail += 1
            tqdm.write(f"  [失败] {fname}: {e}")

    return n_ok, n_fail


def main() -> None:
    parser = argparse.ArgumentParser(description="K-Space 截断 MRI 下采样 HR→LR")
    parser.add_argument("--dirs", nargs="+", default=["t2extrct", "test", "val"])
    parser.add_argument("--hr-size", type=int, default=256)
    parser.add_argument("--lr-size", type=int, default=64)
    parser.add_argument("--base", type=str, default=None)
    args = parser.parse_args()

    base = args.base if args.base else str(Path(__file__).resolve().parent.parent)
    total_ok, total_fail = 0, 0

    for d in args.dirs:
        root = os.path.join(base, d)
        n_ok, n_fail = process_directory(root, args.hr_size, args.lr_size)
        total_ok += n_ok
        total_fail += n_fail

    print(f"\n完成: 成功 {total_ok}, 失败 {total_fail}")


if __name__ == "__main__":
    main()
