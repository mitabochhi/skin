# -*- coding: utf-8 -*-
"""33_make_lesion_crops.py — 用系统分割集成给全部图像裁出病灶区域。

输出 outputs/deep_classify/crops/{train,val}/{stem}.jpg（掩膜 bbox 外扩 15% 的原图裁剪），
供 34 号深度分类做病灶级输入。分割与 05 号 Demo 完全同口径：双 U-Net 集成 + TTA5。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from configs.config import IMG_SIZE, CHECKPOINT_DIR, PROJECT_ROOT as ROOT  # noqa: E402,F811

OUT = PROJECT_ROOT / "outputs" / "deep_classify" / "crops"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS: list = []
MARGIN = 0.15


def load_seg():
    import segmentation_models_pytorch as smp
    for name, w in [("unet_best.pth", 0.5), ("unet_bnd.pth", 0.5)]:
        ck = torch.load(CHECKPOINT_DIR / name, map_location=DEV, weights_only=False)
        m = smp.Unet(encoder_name=ck.get("encoder", "resnet34"), encoder_weights=None,
                     in_channels=3, classes=1).to(DEV)
        m.load_state_dict(ck["model"])
        m.eval()
        MODELS.append((m, w))
    print("分割成员:", [n for n, _ in [("unet_best.pth", 0), ("unet_bnd.pth", 0)]][:len(MODELS)])


_TTA = [
    (lambda t: t, lambda p: p),
    (lambda t: torch.flip(t, [3]), lambda p: torch.flip(p, [2])),
    (lambda t: torch.flip(t, [2]), lambda p: torch.flip(p, [1])),
    (lambda t: torch.rot90(t, 1, [2, 3]), lambda p: torch.rot90(p, -1, [1, 2])),
    (lambda t: torch.rot90(t, -1, [2, 3]), lambda p: torch.rot90(p, 1, [1, 2])),
]


@torch.no_grad()
def prob_ensemble(x: torch.Tensor) -> torch.Tensor:
    total = torch.zeros(x.shape[0], x.shape[2], x.shape[3], device=x.device)
    w_sum = sum(w for _, w in MODELS)
    for model, w in MODELS:
        for fwd, inv in _TTA:
            total += (w / w_sum) * inv(torch.sigmoid(model(fwd(x)))[:, 0])
    return total / len(_TTA)


def lesion_crop(img_rgb: np.ndarray) -> np.ndarray:
    """img_rgb: 原图 RGB uint8。分割@256 → 掩膜 bbox 外扩 15% → 原图裁剪。"""
    h, w = img_rgb.shape[:2]
    x = torch.tensor(img_rgb, dtype=torch.float32).permute(2, 0, 1)[None] / 255.0
    x = torch.nn.functional.interpolate(x, size=(IMG_SIZE, IMG_SIZE),
                                        mode="bilinear", align_corners=False).to(DEV)
    p = prob_ensemble(x)[0].cpu().numpy()
    m = p >= 0.5
    if not m.any():
        return img_rgb  # 无掩膜：整图
    ys, xs = np.where(m)
    y0, y1 = ys.min() / IMG_SIZE, (ys.max() + 1) / IMG_SIZE
    x0, x1 = xs.min() / IMG_SIZE, (xs.max() + 1) / IMG_SIZE
    bh, bw = y1 - y0, x1 - x0
    y0, y1 = max(0.0, y0 - MARGIN * bh), min(1.0, y1 + MARGIN * bh)
    x0, x1 = max(0.0, x0 - MARGIN * bw), min(1.0, x1 + MARGIN * bw)
    Y0, Y1 = int(y0 * h), int(np.ceil(y1 * h))
    X0, X1 = int(x0 * w), int(np.ceil(x1 * w))
    return img_rgb[Y0:Y1, X0:X1]


def run_split(split: str, stems) -> None:
    (OUT / split).mkdir(parents=True, exist_ok=True)
    n = 0
    for i, stem in enumerate(stems, 1):
        dst = OUT / split / f"{stem}.jpg"
        if dst.exists():
            continue
        src = PROJECT_ROOT / "data" / "processed" / split / "images" / f"{stem}.jpg"
        img = np.asarray(Image.open(src).convert("RGB"))
        crop = lesion_crop(img)
        Image.fromarray(crop).save(dst, quality=95)
        n += 1
        if i % 200 == 0:
            print(f"  {split} {i}/{len(stems)}", flush=True)
    print(f"{split}: 新裁 {n} 张 -> {OUT / split}", flush=True)


if __name__ == "__main__":
    load_seg()
    df = pd.read_csv(PROJECT_ROOT / "outputs" / "abcd_classify_dataset.csv")
    run_split("train", df[df.split == "train"].stem.values)
    run_split("val", df[df.split == "val"].stem.values)
