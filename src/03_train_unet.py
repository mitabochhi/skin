"""
第 3 步：预训练 U-Net 迁移微调（segmentation-models-pytorch）

要点
----
- 主干 encoder 用 ImageNet 预训练的 ResNet34（冻结浅层可选）
- 输入 256x256，BCE + Dice 联合损失
- 固定种子（全局 config.RANDOM_SEED），划分沿用 01 步的 splits
- 目标是"跑通 + 明显超过 Otsu 基线"，不刷指标
- 产出：
    checkpoints/unet_best.pth     （按 val IoU 保存最优）
    outputs/train_log.csv         （每 epoch 记录，周报可直接引用）
    outputs/unet_summary.json     （val 上的 IoU/Dice/FPS 汇总）
    outputs/previews/unet_vis_val.png

用法
----
    python src/03_train_unet.py                  # 默认 15 epoch
    python src/03_train_unet.py --epochs 3       # 快速验证
    python src/03_train_unet.py --freeze-encoder # 冻结 encoder（小数据更稳，更"迁移"）
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (  # noqa: E402
    CHECKPOINT_DIR, IMG_SIZE, OUTPUT_DIR, PROCESSED_DIR, RANDOM_SEED,
)
from src.pipeline_utils import overlay_mask, read_mask, to_3ch  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 复现性
# ============================================================
def set_all_seed(seed: int) -> None:
    """python / numpy / torch / cuda 全部固定。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 损失：BCE + Dice
# ============================================================
class BCEDiceLoss(nn.Module):
    """BCE 稳定梯度，Dice 直接优化重叠度，两者加权相加，分割任务常用组合。"""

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


# ============================================================
# 指标（batch 级）
# ============================================================
@torch.no_grad()
def batch_iou_dice(logits, targets, thr: float = 0.5):
    preds = (torch.sigmoid(logits) > thr).float()
    inter = (preds * targets).sum(dim=(1, 2, 3))
    union = ((preds + targets) > 0).float().sum(dim=(1, 2, 3))
    p = preds.sum(dim=(1, 2, 3))
    g = targets.sum(dim=(1, 2, 3))
    iou = torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(inter))
    dice = torch.where(p + g > 0, 2 * inter / (p + g).clamp(min=1), torch.ones_like(inter))
    return iou.mean().item(), dice.mean().item()


# ============================================================
# 训练 / 验证一个 epoch
# ============================================================
def run_epoch(model, loader, criterion, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    total_loss = ious = dices = 0.0
    n = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for img, mask, _ in loader:
            img = img.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)

            logits = model(img)
            loss = criterion(logits, mask)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            bs = img.size(0)
            total_loss += loss.item() * bs
            i, d = batch_iou_dice(logits, mask)
            ious += i * bs
            dices += d * bs
            n += bs

    return total_loss / n, ious / n, dices / n


# ============================================================
# 主流程
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--freeze-encoder", action="store_true",
                    help="冻结 encoder 参数，只训练 decoder")
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    from src.dataset import build_dataloader  # 依赖 torch，延迟导入

    set_all_seed(RANDOM_SEED)
    torch.backends.cudnn.benchmark = True

    print("=" * 66)
    print(f"U-Net 迁移微调 | encoder={args.encoder} | freeze={args.freeze_encoder}")
    print(f"seed={RANDOM_SEED} size={IMG_SIZE} epochs={args.epochs} bs={args.batch_size} lr={args.lr}")
    print(f"device={DEVICE}  cuda={torch.cuda.is_available()}")
    print("=" * 66)

    train_dl = build_dataloader("train", args.batch_size, args.num_workers, augment_flag=True)
    val_dl = build_dataloader("val", args.batch_size, args.num_workers, augment_flag=False)
    print(f"train={len(train_dl.dataset)}  val={len(val_dl.dataset)}")

    # ---- 模型：ImageNet 预训练 encoder + 随机初始化 decoder ----
    import segmentation_models_pytorch as smp
    model = smp.Unet(
        encoder_name=args.encoder,
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    ).to(DEVICE)

    if args.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False
        print("encoder 已冻结（只微调 decoder）")

    criterion = BCEDiceLoss()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ---- 训练循环 ----
    best_iou = -1.0
    log_rows = []
    ckpt_path = CHECKPOINT_DIR / "unet_best.pth"
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_iou, tr_dice = run_epoch(model, train_dl, criterion, optimizer)
        va_loss, va_iou, va_dice = run_epoch(model, val_dl, criterion)
        scheduler.step()
        dt = time.time() - t0

        mark = ""
        if va_iou > best_iou:
            best_iou = va_iou
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_iou": va_iou, "encoder": args.encoder,
                        "img_size": IMG_SIZE, "seed": RANDOM_SEED}, ckpt_path)
            mark = "  <- best"

        row = {"epoch": epoch, "train_loss": round(tr_loss, 4),
               "train_iou": round(tr_iou, 4), "train_dice": round(tr_dice, 4),
               "val_loss": round(va_loss, 4), "val_iou": round(va_iou, 4),
               "val_dice": round(va_dice, 4), "sec": round(dt, 1)}
        log_rows.append(row)
        print(f"ep {epoch:02d}/{args.epochs}  loss {tr_loss:.4f}/{va_loss:.4f}  "
              f"IoU {tr_iou:.4f}/{va_iou:.4f}  Dice {va_dice:.4f}  {dt:.0f}s{mark}")

    # ---- 训练日志 ----
    log_csv = OUTPUT_DIR / "train_log.csv"
    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        w.writeheader()
        w.writerows(log_rows)
    print(f"\n训练日志 -> {log_csv}")

    # ---- 用最优权重在 val 上测 FPS 并汇总 ----
    ck = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ck["model"])
    model.eval()

    # FPS：单张推理计时
    img, _, _ = val_dl.dataset[0]
    x = img[None].to(DEVICE)
    with torch.no_grad():
        for _ in range(5):
            model(x)                      # 预热
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50):
            model(x)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        fps = 50 / (time.time() - t0)

    summary = {
        "method": f"U-Net ({args.encoder}, imagenet-pretrained)",
        "freeze_encoder": args.freeze_encoder,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "seed": RANDOM_SEED, "img_size": IMG_SIZE, "device": str(DEVICE),
        "best_epoch": ck["epoch"],
        "val_iou": round(ck["val_iou"], 4),
        "val_dice": round(float(np.mean([r['val_dice'] for r in log_rows])), 4),
        "fps_gpu": round(fps, 1),
        "checkpoint": str(ckpt_path),
    }
    # val Dice 用最优 epoch 的值更严谨：重算一遍
    _, _, val_dice_best = run_epoch(model, val_dl, criterion)
    summary["val_dice"] = round(val_dice_best, 4)

    with open(OUTPUT_DIR / "unet_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # ---- 可视化：原图 / GT / U-Net 叠加 ----
    vis_dir = OUTPUT_DIR / "previews"
    vis_dir.mkdir(parents=True, exist_ok=True)
    stems = val_dl.dataset.stems[:6]
    cells = []
    for stem in stems:
        img = (val_dl.dataset[val_dl.dataset.stems.index(stem)][0].numpy() * 255
               ).transpose(1, 2, 0).astype(np.uint8)
        gt = read_mask(PROCESSED_DIR / "val" / "masks" / f"{stem}.png")
        with torch.no_grad():
            pred = (torch.sigmoid(model(torch.from_numpy(img.transpose(2, 0, 1)
                     [None].astype(np.float32) / 255.0).to(DEVICE)))[0, 0]
                    .cpu().numpy() > 0.5).astype(np.uint8)
        cells.append(np.hstack([img, to_3ch(gt), overlay_mask(img, pred)]))
    vis_path = vis_dir / "unet_vis_val.png"
    cv2.imwrite(str(vis_path), cv2.cvtColor(np.vstack(cells), cv2.COLOR_RGB2BGR))
    print(f"可视化 -> {vis_path}")
    print("\n下一步：python src/05_demo_cli.py <图片路径>")


if __name__ == "__main__":
    import cv2  # noqa: F401  (可视化用到，放在底部避免 CPU 环境多余导入)
    main()
