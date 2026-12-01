"""
第 11 步：高分辨率训练 —— 让模型在原图尺度上学边界

问题回顾
--------
09 步已经排除了所有"推理端"方案：
    M1 用 256 训练好的模型跑 512 推理 → IoU −0.115、HD95 62（尺度错配，网络直接糊成一片）
    M2 +hflip TTA                        → 仍 −0.102
    M3 +GrabCut 后处理                   → 仍不如基线
10 步在 256 上加 boundary loss，边界项量级调对后确实在优化，
但收益只有 IoU +0.003 / 边界F1 +0.005，凹陷误填反而变大 —— 撞到天花板了。

天花板来自哪里
--------------
ISIC 原图平均 767×1022，GT 也是原尺寸手工标注。
01 步为了统一输入，把图像和 GT 一起缩到 256 —— 边界细节被压掉约 3~4 倍。
模型在 256 上学到的"边界"本身就是被低通滤波过的版本，
再想让它输出比训练标注更细的轮廓，不可能。

所以这一步换的是"输入分辨率"这个变量，其余全部保持不变做对照：
    - 损失：BCE + Dice（与 03 步完全一致，先不叠边界项，隔离变量）
    - 增强、优化器、epoch 数、选模标准：与 03 步一致
    - 唯一区别：图像与 GT 都按原尺寸 GT 缩到 512（最近邻），而非 256

评估仍回到 256（把 512 概率图下采样），保证与历史指标逐像素可比。

用法
----
    python src/11_train_512.py                  # 默认 512 / 10 epoch
    python src/11_train_512.py --size 384 --epochs 8   # 显存或时间不够时降一档

产出
----
    checkpoints/unet_512.pth
    outputs/train_log_512.csv
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (  # noqa: E402
    AUG_CFG, CHECKPOINT_DIR, OUTPUT_DIR, RAW_DIRS, RANDOM_SEED, SPLIT_DIR,
)
from src.pipeline_utils import augment, read_image  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 数据：图像与 GT 都按原始 GT 的分辨率缩放到 size
# ============================================================
class HiResDataset(Dataset):
    """直接从原始数据读，不经过 data/processed 的 256 缓存。

    val 里 519 张来自 Training 集、100 张 test 来自官方 Validation 集，
    所以图像和 GT 都要在两个目录里回退查找。
    """

    def __init__(self, split: str, size: int = 512, augment_flag: bool | None = None):
        self.split = split
        self.size = size
        self.augment_flag = (split == "train") if augment_flag is None else augment_flag
        self.stems = [ln.strip() for ln in
                      open(SPLIT_DIR / f"{split}.txt", encoding="utf-8") if ln.strip()]
        self.img_dirs = [RAW_DIRS["train_img"], RAW_DIRS["val_img"]]
        self.gt_dirs = [RAW_DIRS["train_mask"], RAW_DIRS["val_mask"]]
        self._seed = RANDOM_SEED

    def _find(self, dirs, name):
        for d in dirs:
            p = d / name
            if p.exists():
                return p
        raise FileNotFoundError(f"{name} 在 {[str(d) for d in dirs]} 都没找到")

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx):
        stem = self.stems[idx]
        img = read_image(self._find(self.img_dirs, f"{stem}.jpg"))          # RGB
        gt_path = self._find(self.gt_dirs, f"{stem}_segmentation.png")
        gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)                 # 原尺寸标注

        s = self.size
        img = cv2.resize(img, (s, s), interpolation=cv2.INTER_LINEAR)
        gt = (cv2.resize(gt, (s, s), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)

        if self.augment_flag:
            rng = np.random.default_rng(self._seed + idx + torch.initial_seed() % (2 ** 31))
            img, gt = augment(img, gt, AUG_CFG, rng)

        return (torch.from_numpy(img.transpose(2, 0, 1).copy()).float() / 255.0,
                torch.from_numpy(gt[None].copy()).float(), stem)


# ============================================================
# 损失与指标：与 03 步完全一致，保证只改分辨率这一个变量
# ============================================================
class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.smooth = smooth

    def forward(self, logits, targets):
        bce = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
        dice = 1 - ((2 * inter + self.smooth) / (union + self.smooth)).mean()
        return self.bce_weight * bce + (1 - self.bce_weight) * dice


@torch.no_grad()
def batch_iou_dice(logits, targets, thr: float = 0.5):
    preds = (torch.sigmoid(logits) > thr).float()
    inter = (preds * targets).sum(dim=(1, 2, 3))
    union = ((preds + targets) > 0).float().sum(dim=(1, 2, 3))
    p, g = preds.sum(dim=(1, 2, 3)), targets.sum(dim=(1, 2, 3))
    iou = torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(inter))
    dice = torch.where(p + g > 0, 2 * inter / (p + g).clamp(min=1), torch.ones_like(inter))
    return iou.mean().item(), dice.mean().item()


def run_epoch(model, loader, criterion, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    tot = ious = dices = 0.0
    n = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for img, mask, _ in loader:
            img = img.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)
            logits = model(img)
            loss = criterion(logits, mask)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            bs = img.size(0)
            tot += loss.item() * bs
            i, d = batch_iou_dice(logits, mask)
            ious += i * bs
            dices += d * bs
            n += bs
    return tot / n, ious / n, dices / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="unet_512.pth")
    ap.add_argument("--init", default="", help="可选：从已有权重初始化（默认 ImageNet encoder 从头微调）")
    args = ap.parse_args()

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    tr = HiResDataset("train", args.size, True)
    va = HiResDataset("val", args.size, False)
    train_dl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                          pin_memory=True, drop_last=True)
    val_dl = DataLoader(va, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        pin_memory=True)
    print(f"train {len(tr)} / val {len(va)} | {args.size}px | bs {args.batch_size} | "
          f"lr {args.lr} | {args.epochs} ep | {DEVICE}")

    import segmentation_models_pytorch as smp
    model = smp.Unet(encoder_name="resnet34", encoder_weights="imagenet",
                     in_channels=3, classes=1).to(DEVICE)
    if args.init:
        ck = torch.load(Path(args.init), map_location=DEVICE)
        model.load_state_dict(ck["model"])
        print(f"从 {Path(args.init).name} 初始化（val_iou={ck.get('val_iou')}）")

    criterion = BCEDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_iou = -1.0
    rows = []
    out_ckpt = CHECKPOINT_DIR / args.out
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_iou, tr_dice = run_epoch(model, train_dl, criterion, optimizer)
        va_loss, va_iou, va_dice = run_epoch(model, val_dl, criterion)
        scheduler.step()

        mark = ""
        if va_iou > best_iou:
            best_iou = va_iou
            torch.save({"model": model.state_dict(), "epoch": ep, "val_iou": va_iou,
                        "encoder": "resnet34", "img_size": args.size,
                        "seed": RANDOM_SEED, "note": f"trained at {args.size}"}, out_ckpt)
            mark = "  <- best"
        rows.append({"epoch": ep, "size": args.size,
                     "train_loss": round(tr_loss, 4), "val_loss": round(va_loss, 4),
                     "val_iou": round(va_iou, 4), "val_dice": round(va_dice, 4),
                     "sec": round(time.time() - t0, 1)})
        print(f"ep {ep:02d}/{args.epochs}  loss {tr_loss:.4f}/{va_loss:.4f}  "
              f"IoU {tr_iou:.4f}/{va_iou:.4f}  Dice {va_dice:.4f}  "
              f"{time.time()-t0:.0f}s{mark}", flush=True)

    log_csv = OUTPUT_DIR / f"train_log_{args.size}.csv"
    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n训练日志 -> {log_csv}")
    print(f"最优权重 -> {out_ckpt}  (val IoU {best_iou:.4f})")
    print("注意：这里的 val IoU 是在 512 分辨率上算的，与 256 口径不可直接比较；"
          "跨口径对比请用 src/09_boundary_fix.py 统一回到 256 评估。")


if __name__ == "__main__":
    main()
