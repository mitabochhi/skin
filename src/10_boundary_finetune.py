"""
第 10 步：边界损失微调 —— 正面修"平滑凸包"

为什么非做这一步
----------------
09 步已经把推理端的三条路都试过了，全都不行：

    M1  512 高分辨率推理   IoU −0.115，HD95 暴涨到 62（训练在 256，尺度错配）
    M2  512 + hflip TTA    只是把错误平均一遍，仍 −0.102
    M3  + GrabCut 后处理   拉回一部分，但仍不如基线，且引入新的假阳性

说明误差不是推理方式的问题，而是**训练目标本身**的问题：
BCE + Dice 只关心"重叠了多少面积"，对边界形状不敏感。
模型把病灶的凹陷填平成一个凸团时，面积变化很小，Dice 几乎不掉，
所以网络没有动力去学凹陷 —— 损失函数里根本没有这项约束。

修法：在损失里显式加边界项（Kervadec et al., MIDL 2019 的 boundary loss）

    L_leak = mean( prob(x) · relu(φ_GT(x)) )

φ_GT 是 GT 边界的 signed distance map：病灶内部为负、外部为正、边界为 0。
预测概率一旦漏到 GT 边界之外，φ>0 就直接变成惩罚，且惩罚强度正比于
"漏出去多远" —— 正好对上"包成一整个凸团"的行为模式。
取 relu 只惩罚外漏、不惩罚内缩（内缩由 Dice 管），避免两项互相拉扯。

用法
----
    python src/10_boundary_finetune.py                  # 默认 12 epoch
    python src/10_boundary_finetune.py --epochs 8 --lambda-b 1.0
    python src/10_boundary_finetune.py --lambda-b 0     # 消融：等于纯 BCE+Dice 续训

产出
----
    checkpoints/unet_bnd.pth        边界损失微调后的权重
    outputs/train_log_bnd.csv       逐 epoch 日志（含各项损失分量）
"""
from __future__ import annotations

import argparse
import csv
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

from configs.config import CHECKPOINT_DIR, IMG_SIZE, OUTPUT_DIR, RANDOM_SEED  # noqa: E402
from src.dataset import ISICDataset  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# GT 的 signed distance map
# ============================================================
def signed_distance(gt01: np.ndarray, normalize: bool = False) -> np.ndarray:
    """病灶内部为负、外部为正、边界≈0。

    用 cv2.distanceTransform 两次：一次算前景到背景的距离（内部），
    一次算背景到前景的距离（外部），相减即 signed distance。

    注意 normalize 的选择很关键（这是第一版失败的原因）：
    归一化到 [-1,1] 后，边界项量级只有 1e-3，而 BCE+Dice 是 1e-1，
    权重差 70 倍 —— 等于没加，12 epoch 跑完指标原地不动。
    所以默认**保留像素距离**：漏出去 1px 和 20px 的惩罚差 20 倍，
    梯度足够强，λ 只需 0.02 就能和主损失同量级。
    """
    fg = (gt01 > 0.5).astype(np.uint8)
    if fg.sum() == 0:
        return np.ones_like(gt01, dtype=np.float32)      # 没有病灶：全图都在"外部"
    if fg.all():
        return -np.ones_like(gt01, dtype=np.float32)
    d_in = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    d_out = cv2.distanceTransform(1 - fg, cv2.DIST_L2, 5)
    phi = (d_out - d_in).astype(np.float32)
    if not normalize:
        return phi
    m = float(np.abs(phi).max())
    return phi / (m + 1e-6)


class BndDataset(Dataset):
    """在现有 ISICDataset 外面包一层，顺带产出 phi。

    phi 必须在使用增强后的 mask 上算，所以放在 __getitem__ 里而不是预处理阶段。
    cv2.distanceTransform 在 256×256 上约 0.2ms，对训练速度基本无影响。
    """

    def __init__(self, base: ISICDataset, normalize: bool = False):
        self.base = base
        self.normalize = normalize

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, mask, stem = self.base[i]
        phi = signed_distance(mask[0].numpy(), self.normalize)
        return img, mask, torch.from_numpy(phi).unsqueeze(0), stem


# ============================================================
# 损失：BCE + Dice（原有）+ λ·边界外漏惩罚
# ============================================================
class BCEDiceLoss(nn.Module):
    """与 03 步保持完全一致，便于对比"只换损失"这一项的影响。"""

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


class BoundaryAwareLoss(nn.Module):
    """λ 从 0 线性 warmup 到上限：前期靠 BCE+Dice 稳住，后期再让边界项发力。"""

    def __init__(self, lambda_max: float = 1.0, warmup_frac: float = 0.30):
        super().__init__()
        self.base = BCEDiceLoss()
        self.lambda_max = lambda_max
        self.warmup_frac = warmup_frac
        self.lam = 0.0

    def set_progress(self, frac: float) -> None:
        if self.lambda_max <= 0 or frac < self.warmup_frac:
            self.lam = 0.0
            return
        t = (frac - self.warmup_frac) / max(1e-6, 1.0 - self.warmup_frac)
        self.lam = self.lambda_max * t

    def forward(self, logits, targets, phi):
        base = self.base(logits, targets)
        if self.lam <= 0:
            return base, base, torch.zeros((), device=logits.device)
        prob = torch.sigmoid(logits)
        leak = torch.relu(phi)
        bnd = (prob * leak).mean()
        return base + self.lam * bnd, base, bnd


# ============================================================
# 一个 epoch
# ============================================================
def run_epoch(model, loader, criterion, optimizer=None, progress_hook=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    tot = base_tot = bnd_tot = 0.0
    ious = dices = 0.0
    n = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for img, mask, phi, _ in loader:
            img = img.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)
            phi = phi.to(DEVICE, non_blocking=True)

            logits = model(img)
            loss, base_loss, bnd_loss = criterion(logits, mask, phi)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if progress_hook:
                    progress_hook()

            bs = img.size(0)
            with torch.no_grad():
                pred = (torch.sigmoid(logits) > 0.5).float()
                inter = (pred * mask).sum(dim=(1, 2, 3))
                union = ((pred + mask) > 0).float().sum(dim=(1, 2, 3))
                p_sum, g_sum = pred.sum(dim=(1, 2, 3)), mask.sum(dim=(1, 2, 3))
                iou = torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(inter))
                dice = torch.where(p_sum + g_sum > 0,
                                   2 * inter / (p_sum + g_sum).clamp(min=1),
                                   torch.ones_like(inter))
            tot += loss.item() * bs
            base_tot += float(base_loss) * bs if torch.is_tensor(base_loss) else base_loss * bs
            bnd_tot += float(bnd_loss) * bs
            ious += iou.mean().item() * bs
            dices += dice.mean().item() * bs
            n += bs

    return tot / n, base_tot / n, bnd_tot / n, ious / n, dices / n


# ============================================================
# 主流程
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-4, help="微调用小学习率，别把预训练特征冲掉")
    ap.add_argument("--lambda-b", type=float, default=0.02,
                    help="边界项权重上限（phi 用像素距离时 0.02 与主损失同量级；0 = 纯续训对照）")
    ap.add_argument("--phi-norm", action="store_true",
                    help="把 phi 归一化到 [-1,1]（会让边界项弱 70 倍，仅作对照，不推荐）")
    ap.add_argument("--warmup", type=float, default=0.30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="unet_bnd.pth")
    args = ap.parse_args()

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # ---- 数据 ----
    tr = BndDataset(ISICDataset("train", augment_flag=True), args.phi_norm)
    va = BndDataset(ISICDataset("val", augment_flag=False), args.phi_norm)
    train_dl = DataLoader(tr, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.workers, pin_memory=True, drop_last=True)
    val_dl = DataLoader(va, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=True)
    print(f"train {len(tr)} / val {len(va)} | bs {args.batch_size} | "
          f"λ_max {args.lambda_b} | lr {args.lr} | {args.epochs} ep | {DEVICE}")

    # ---- 模型：从 03 步最优权重继续（不是从头训） ----
    import segmentation_models_pytorch as smp
    src_ckpt = CHECKPOINT_DIR / "unet_best.pth"
    ck = torch.load(src_ckpt, map_location=DEVICE)
    model = smp.Unet(encoder_name=ck.get("encoder", "resnet34"),
                     encoder_weights=None, in_channels=3, classes=1).to(DEVICE)
    model.load_state_dict(ck["model"])
    print(f"起点权重 {src_ckpt.name}  ep={ck.get('epoch')}  val_iou={ck.get('val_iou'):.4f}")

    criterion = BoundaryAwareLoss(args.lambda_b, args.warmup)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = max(1, len(train_dl) * args.epochs)
    step = {"n": 0}

    def hook():
        step["n"] += 1
        criterion.set_progress(step["n"] / total_steps)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ---- 训练 ----
    best_iou = -1.0
    rows = []
    out_ckpt = CHECKPOINT_DIR / args.out
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_base, tr_bnd, tr_iou, tr_dice = run_epoch(
            model, train_dl, criterion, optimizer, hook)
        va_loss, va_base, va_bnd, va_iou, va_dice = run_epoch(model, val_dl, criterion)
        scheduler.step()

        mark = ""
        if va_iou > best_iou:
            best_iou = va_iou
            torch.save({"model": model.state_dict(), "epoch": ep, "val_iou": va_iou,
                        "encoder": ck.get("encoder", "resnet34"), "img_size": IMG_SIZE,
                        "loss": f"bce+dice+{args.lambda_b}*boundary_leak",
                        "seed": RANDOM_SEED}, out_ckpt)
            mark = "  <- best"
        rows.append({"epoch": ep, "lam": round(criterion.lam, 3),
                     "train_loss": round(tr_loss, 4), "train_bnd": round(tr_bnd, 5),
                     "val_loss": round(va_loss, 4), "val_bnd": round(va_bnd, 5),
                     "val_iou": round(va_iou, 4), "val_dice": round(va_dice, 4),
                     "sec": round(time.time() - t0, 1)})
        print(f"ep {ep:02d}/{args.epochs}  λ {criterion.lam:.2f}  "
              f"loss {tr_loss:.4f}/{va_loss:.4f} (bnd {tr_bnd:.5f})  "
              f"IoU {tr_iou:.4f}/{va_iou:.4f}  Dice {va_dice:.4f}  "
              f"{time.time()-t0:.0f}s{mark}", flush=True)

    log_csv = OUTPUT_DIR / "train_log_bnd.csv"
    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n训练日志 -> {log_csv}")
    print(f"最优权重 -> {out_ckpt}  (val IoU {best_iou:.4f})")


if __name__ == "__main__":
    main()
