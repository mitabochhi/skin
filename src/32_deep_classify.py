# -*- coding: utf-8 -*-
"""32_deep_classify.py — 深度分类：ResNet18 微调判良恶性（回应老师"正确率至少 0.85"）。

口径（与 20/30 号一致，不碰 val 调参）：
- 训练：train 带官方标签 1965 张，5 折 StratifiedKFold(seed=42) 交叉训练
- ResNet18（ImageNet 预训练权重）微调，BCE(pos_weight) 处理类不平衡
- 阈值：只用 OOF（train 折外预测）上选最高正确率点，val 只套用
- 另出：CNN+手工特征(11 维 LR) 概率平均集成
- 输出：AUC / 阈值口径正确率 / bootstrap CI / 混淆矩阵，全部落 outputs/deep_classify/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from configs.config import RANDOM_SEED  # noqa: E402

OUT = PROJECT_ROOT / "outputs" / "deep_classify"
OUT.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224
EPOCHS = 12
BATCH = 32
N_FOLDS = 5

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def img_path(stem: str, split: str) -> Path:
    return PROJECT_ROOT / "data" / "processed" / split / "images" / f"{stem}.jpg"


# ---------------- 数据 ----------------
train_tf = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation((90, 90)),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
    transforms.RandomCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class LesionDS(Dataset):
    """train 图像 + 增广；__getitem__ 返回 (图, 索引)，标签用 ys[idx] 取。"""

    def __init__(self, stems, tf):
        self.stems, self.tf = list(stems), tf

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        im = Image.open(img_path(self.stems[i], "train")).convert("RGB")
        return self.tf(im), int(i)


class ValDS(Dataset):
    def __init__(self, stems):
        self.stems = list(stems)
        self.tf = eval_tf

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        im = Image.open(img_path(self.stems[i], "val")).convert("RGB")
        return self.tf(im), i


@torch.no_grad()
def predict(model, ds, bs=64):
    model.eval()
    dl = DataLoader(ds, batch_size=bs, num_workers=2)
    out = torch.zeros(len(ds))
    for x, idx in dl:
        with torch.autocast("cuda"):
            logit = model(x.to(DEV)).squeeze(1).float()
        p = torch.sigmoid(logit).cpu()
        out[idx] = p
        # TTA：水平翻转
        with torch.autocast("cuda"):
            logit_t = model(torch.flip(x, dims=[3]).to(DEV)).squeeze(1).float()
        out[idx] = (out[idx] + torch.sigmoid(logit_t).cpu()) / 2
    return out.numpy()


def train_one_fold(tr_stems, tr_y, epochs=EPOCHS):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(512, 1)
    model = model.to(DEV)
    pos_w = torch.tensor([(tr_y == 0).sum() / max((tr_y == 1).sum(), 1)],
                         dtype=torch.float32, device=DEV)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ds = LesionDS(tr_stems, train_tf)
    ys_t = torch.tensor(tr_y, dtype=torch.float32)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=2,
                    persistent_workers=True, drop_last=False)
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, idx in dl:
            y = ys_t[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                loss = crit(model(x.to(DEV)).squeeze(1).float(), y.to(DEV))
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(y)
        sched.step()
        print(f"    ep{ep + 1}/{epochs} loss={tot / len(ds):.4f}", flush=True)
    return model


def auc_fast(y, p):
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    n1, n0 = int(y.sum()), int((y == 0).sum())
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_ci(y, p, stat="auc", B=2000, seed=42):
    rng = np.random.default_rng(seed)
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    n = len(y)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        yy, pp = y[idx], p[idx]
        if yy.sum() in (0, len(yy)):
            continue
        vals.append(auc_fast(yy, pp) if stat == "auc" else float(
            (((pp >= THR_BEST).astype(int)) == yy).mean()))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


if __name__ == "__main__":
    torch.manual_seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)
    df = pd.read_csv(PROJECT_ROOT / "outputs" / "abcd_classify_dataset.csv")
    tr = df[df.split == "train"].reset_index(drop=True)
    va = df[df.split == "val"].reset_index(drop=True)
    y_tr = tr.y.values.astype(int)
    print(f"train n={len(tr)} 恶性={int(y_tr.sum())} | val n={len(va)} 恶性={int(va.y.sum())}", flush=True)

    # ---- 5 折交叉训练 ----
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    oof = np.full(len(tr), np.nan)
    val_prob_sum = np.zeros(len(va))
    fold_aucs = []
    for k, (fit_idx, oof_idx) in enumerate(skf.split(tr, y_tr), 1):
        print(f"-- fold {k}/{N_FOLDS} --", flush=True)
        fit_s = tr.stem.values[fit_idx]; fit_y = y_tr[fit_idx]
        oof_s = tr.stem.values[oof_idx]; oof_y = y_tr[oof_idx]
        model = train_one_fold(fit_s, fit_y)
        poof = predict(model, LesionDS(oof_s, eval_tf))
        oof[oof_idx] = poof
        fa = auc_fast(oof_y, poof); fold_aucs.append(fa)
        print(f"    fold OOF AUC={fa:.4f}", flush=True)
        val_prob_sum += predict(model, ValDS(va.stem.values))
        torch.save(model.state_dict(), OUT / f"resnet18_fold{k}.pt")
        del model
        torch.cuda.empty_cache()

    p_cnn_tr, p_cnn_va = oof, val_prob_sum / N_FOLDS
    y_va = va.y.values.astype(int)
    auc_oof = auc_fast(y_tr, p_cnn_tr)
    auc_va = auc_fast(y_va, p_cnn_va)
    print(f"\nCNN OOF AUC={auc_oof:.4f} (折均值 {np.mean(fold_aucs):.4f}) | val AUC={auc_va:.4f}", flush=True)

    # ---- 阈值只用 OOF 选 ----
    global THR_BEST
    rows = []
    for thr in np.arange(0.20, 0.85, 0.01):
        pred = (p_cnn_tr >= thr).astype(int)
        ok = np.isfinite(p_cnn_tr)
        rows.append((round(float(thr), 2), float((pred[ok] == y_tr[ok]).mean())))
    THR_BEST = max(rows, key=lambda r: r[1])[0]
    acc_oof = max(r[1] for r in rows)
    pred_va = (p_cnn_va >= THR_BEST).astype(int)
    ok = np.isfinite(p_cnn_va)
    acc_va = float((pred_va[ok] == y_va[ok]).mean())
    sens = float(pred_va[ok][y_va[ok] == 1].mean())
    spec = float((pred_va[ok][y_va[ok] == 0] == 0).mean())
    print(f"OOF 最高正确率阈值 thr={THR_BEST} (OOF acc={acc_oof:.4f})")
    print(f"val acc={acc_va:.4f} sens={sens:.3f} spec={spec:.3f}", flush=True)

    # ---- 手工特征 11 维 LR（train 拟合，val 概率）----
    BASE = ["asym", "ellip", "bgrad", "c_hetero", "diam_rel"]
    EXT = ["std_a", "dE", "glcm_con", "solidity", "rim_dE", "ncolor"]
    cols = BASE + EXT
    X_tr = tr[cols].values; X_va = va[cols].values
    ok_tr = np.isfinite(X_tr).all(1); ok_va = np.isfinite(X_va).all(1)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    lr.fit(X_tr[ok_tr], y_tr[ok_tr])
    p_lr_tr = np.full(len(tr), np.nan); p_lr_tr[ok_tr] = lr.predict_proba(X_tr[ok_tr])[:, 1]
    p_lr_va = np.full(len(va), np.nan); p_lr_va[ok_va] = lr.predict_proba(X_va[ok_va])[:, 1]

    # ---- 集成：概率平均（两边都 z 变换后平均再 sigmoid）----
    def z(p):
        ok = np.isfinite(p)
        m, s = np.nanmean(p), np.nanstd(p)
        q = (p - m) / s; q[~ok] = np.nan
        return 1 / (1 + np.exp(-q))
    p_ens_tr = (z(p_cnn_tr) + z(p_lr_tr)) / 2
    p_ens_va = (z(p_cnn_va) + z(p_lr_va)) / 2
    rows2 = []
    for thr in np.arange(0.20, 0.85, 0.01):
        okk = np.isfinite(p_ens_tr)
        rows2.append((round(float(thr), 2), float((((p_ens_tr[okk] >= thr).astype(int)) == y_tr[okk]).mean())))
    thr_ens = max(rows2, key=lambda r: r[1])[0]
    ok_e = np.isfinite(p_ens_va)
    pred_e = (p_ens_va[ok_e] >= thr_ens).astype(int)
    acc_ens = float((pred_e == y_va[ok_e]).mean())
    sens_e = float(pred_e[y_va[ok_e] == 1].mean())
    spec_e = float((pred_e[y_va[ok_e] == 0] == 0).mean())
    auc_ens = auc_fast(y_va, p_ens_va)
    print(f"\n集成(CNN+11维LR) thr={thr_ens}: val acc={acc_ens:.4f} sens={sens_e:.3f} spec={spec_e:.3f} AUC={auc_ens:.4f}")

    # ---- bootstrap CI ----
    lo, hi = boot_ci(y_va, p_cnn_va, "auc")
    lo2, hi2 = boot_ci(y_va, p_ens_va, "auc")
    print(f"val AUC 95%CI: CNN [{lo:.3f},{hi:.3f}] | 集成 [{lo2:.3f},{hi2:.3f}]")

    # ---- 落盘 ----
    res = dict(n_train=len(tr), n_val=len(va), folds=N_FOLDS, epochs=EPOCHS,
               cnn=dict(oof_auc=round(auc_oof, 4), val_auc=round(auc_va, 4),
                        val_auc_ci=[round(lo, 4), round(hi, 4)],
                        thr=THR_BEST, val_acc=round(acc_va, 4),
                        val_sens=round(sens, 4), val_spec=round(spec, 4),
                        fold_aucs=[round(a, 4) for a in fold_aucs]),
               ensemble=dict(thr=thr_ens, val_acc=round(acc_ens, 4),
                             val_sens=round(sens_e, 4), val_spec=round(spec_e, 4),
                             val_auc=round(auc_ens, 4),
                             val_auc_ci=[round(lo2, 4), round(hi2, 4)]))
    (OUT / "deep_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(dict(stem=va.stem.values, y=y_va, p_cnn=p_cnn_va, p_ens=p_ens_va)) \
        .to_csv(OUT / "val_probs.csv", index=False, encoding="utf-8-sig")
    print("\n落盘:", OUT / "deep_results.json", "| val_probs.csv", flush=True)
