"""
数据集封装：后续 U-Net 训练（第 3 步）和 Demo（第 4 步）直接复用这里。

设计要点
--------
- 读取 01_preprocess.py 产出的 data/processed/{split}/images|masks 与 data/splits/*.txt
- 训练集在线增强；val/test 只 resize 不增强
- 返回 torch.Tensor：image (3,H,W) float32 [0,1]，mask (1,H,W) float32 {0,1}

用法
----
    from src.dataset import ISICDataset, build_dataloader

    ds = ISICDataset(split="train", augment=True)
    dl = build_dataloader("train", batch_size=8, augment=True)
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (  # noqa: E402
    AUG_CFG, IMG_SIZE, PROCESSED_DIR, RANDOM_SEED, SPLIT_DIR,
)
from src.pipeline_utils import augment, read_image, read_mask, resize_pair  # noqa: E402


class ISICDataset(Dataset):
    """
    ISIC 2018 皮肤病变分割数据集。

    参数
    ----
    split     : "train" / "val" / "test"
    augment   : 是否做在线增强（仅训练集建议 True）
    img_size  : 输出尺寸，默认取配置
    """

    def __init__(self, split: str = "train", augment_flag: bool = False,
                 img_size: int = IMG_SIZE):
        self.split = split
        self.augment_flag = augment_flag
        self.img_size = img_size

        split_file = SPLIT_DIR / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(
                f"找不到划分文件 {split_file}，请先运行 python src/01_preprocess.py"
            )
        self.stems = [ln.strip() for ln in
                      split_file.read_text(encoding="utf-8").splitlines() if ln.strip()]

        self.image_dir = PROCESSED_DIR / split / "images"
        self.mask_dir = PROCESSED_DIR / split / "masks"
        # 每个样本固定一个增强随机源，避免多 worker 下不可复现
        self._rng_seed = RANDOM_SEED

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int):
        stem = self.stems[idx]
        img = read_image(self.image_dir / f"{stem}.jpg")
        mask = cv2.imread(str(self.mask_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype(np.uint8)

        img, mask = resize_pair(img, mask, self.img_size)

        if self.augment_flag:
            rng = np.random.default_rng(self._rng_seed + idx + torch.initial_seed() % (2**31))
            img, mask = augment(img, mask, AUG_CFG, rng)

        img_t = torch.from_numpy(img.transpose(2, 0, 1).copy()).float() / 255.0
        mask_t = torch.from_numpy(mask[None].copy()).float()
        return img_t, mask_t, stem


def build_dataloader(split: str, batch_size: int = 8, num_workers: int = 0,
                     augment_flag: bool | None = None) -> DataLoader:
    """构造 DataLoader。augment_flag 默认：train=True，其它=False。"""
    if augment_flag is None:
        augment_flag = split == "train"
    ds = ISICDataset(split=split, augment_flag=augment_flag)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


if __name__ == "__main__":
    for sp in ["train", "val", "test"]:
        ds = ISICDataset(sp)
        x, y, s = ds[0]
        print(f"{sp:5s} n={len(ds):5d}  image={tuple(x.shape)} {x.dtype} "
              f"range=[{x.min():.2f},{x.max():.2f}]  mask={tuple(y.shape)} "
              f"unique={torch.unique(y).tolist()}  stem={s}")
