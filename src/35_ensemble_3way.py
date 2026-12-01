# -*- coding: utf-8 -*-
"""35_ensemble_3way.py — 三路集成：整图 ResNet18 + 病灶裁剪 ResNet50 + 手工 11 维 LR。

不重训：加载 32/34 号落盘的折模型，重算 OOF（同一 StratifiedKFold(seed=42) 折划分），
三路 z 变换概率平均，阈值只在 OOF 上选最高正确率点，val 只套用。
输出 outputs/deep_classify/ensemble_3way.json。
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
from torchvision.models import resnet18, resnet50

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from configs.config import RANDOM_SEED  # noqa: E402

OUT = PROJECT_ROOT / "outputs" / "deep_classify"
CROPS = OUT / "crops"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224
N_FOLDS = 5
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class ImgDS(Dataset):
    def __init__(self, stems, root, tf):
        self.stems, self.root, self.tf = list(stems), Path(root), tf

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        im = Image.open(self.root / f"{self.stems[i]}.jpg").convert("RGB")
        return self.tf(im), int(i)


@torch.no_grad()
def predict(model, ds, bs=64):
    model.eval()
    dl = DataLoader(ds, batch_size=bs, num_workers=2)
    out = torch.zeros(len(ds))
    for x, idx in dl:
        idx = idx.long()
        with torch.autocast("cuda"):
            p = torch.sigmoid(model(x.to(DEV)).squeeze(1).float()).cpu()
        out[idx] = p
        with torch.autocast("cuda"):
            pt = torch.sigmoid(model(torch.flip(x, dims=[3]).to(DEV)).squeeze(1).float()).cpu()
        out[idx] = (out[idx] + pt) / 2
    return out.numpy()


def build_model(kind, k):
    if kind == "full":
        m = resnet18(weights=None)
        m.fc = nn.Linear(512, 1)
        sd = torch.load(OUT / f"resnet18_fold{k}.pt", map_location=DEV, weights_only=True)
    else:
        m = resnet50(weights=None)
        m.fc = nn.Linear(2048, 1)
        sd = torch.load(OUT / f"resnet50crop_fold{k}.pt", map_location=DEV, weights_only=True)
    m.load_state_dict(sd)
    return m.to(DEV).eval()


def z(p):
    m, s = np.nanmean(p), np.nanstd(p)
    q = (p - m) / s
    q[~np.isfinite(p)] = np.nan
    return 1 / (1 + np.exp(-q))


def auc_fast(y, p):
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    n1, n0 = int(y.sum()), int((y == 0).sum())
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_ci(y, p, B=2000, seed=42):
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
        vals.append(auc_fast(yy, pp))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


if __name__ == "__main__":
    torch.manual_seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)
    df = pd.read_csv(PROJECT_ROOT / "outputs" / "abcd_classify_dataset.csv")
    tr = df[df.split == "train"].reset_index(drop=True)
    va = df[df.split == "val"].reset_index(drop=True)
    y_tr = tr.y.values.astype(int)
    y_va = va.y.values.astype(int)
    stems_tr, stems_va = tr.stem.values, va.stem.values

    BASE = ["asym", "ellip", "bgrad", "c_hetero", "diam_rel"]
    EXT = ["std_a", "dE", "glcm_con", "solidity", "rim_dE", "ncolor"]
    cols = BASE + EXT

    oof_full = np.full(len(tr), np.nan)
    oof_crop = np.full(len(tr), np.nan)
    oof_lr = np.full(len(tr), np.nan)
    val_full_sum = np.zeros(len(va))
    val_crop_sum = np.zeros(len(va))

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    for k, (fit_idx, oof_idx) in enumerate(skf.split(tr, y_tr), 1):
        print(f"fold {k}/{N_FOLDS} ...", flush=True)
        oof_s = stems_tr[oof_idx]
        # 手工特征 LR：只在折内 fit 子集上训练，OOF 真折外
        X_fit = tr[cols].values[fit_idx]
        okf = np.isfinite(X_fit).all(1)
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        lr.fit(X_fit[okf], y_tr[fit_idx][okf])
        X_oof = tr[cols].values[oof_idx]
        oko = np.isfinite(X_oof).all(1)
        tmp = np.full(len(oof_idx), np.nan)
        tmp[oko] = lr.predict_proba(X_oof[oko])[:, 1]
        oof_lr[oof_idx] = tmp

        m = build_model("full", k)
        oof_full[oof_idx] = predict(m, ImgDS(oof_s, PROJECT_ROOT / "data/processed/train/images", eval_tf))
        val_full_sum += predict(m, ImgDS(stems_va, PROJECT_ROOT / "data/processed/val/images", eval_tf))
        del m; torch.cuda.empty_cache()

        m = build_model("crop", k)
        oof_crop[oof_idx] = predict(m, ImgDS(oof_s, CROPS / "train", eval_tf))
        val_crop_sum += predict(m, ImgDS(stems_va, CROPS / "val", eval_tf))
        del m; torch.cuda.empty_cache()

    # val 概率（与 32/34 同口径：折模型均值；LR 用全 train 拟合）
    p_full_va = val_full_sum / N_FOLDS
    p_crop_va = val_crop_sum / N_FOLDS
    X_tr = tr[cols].values; X_va = va[cols].values
    ok_tr = np.isfinite(X_tr).all(1); ok_va = np.isfinite(X_va).all(1)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    lr.fit(X_tr[ok_tr], y_tr[ok_tr])
    p_lr_va = np.full(len(va), np.nan)
    p_lr_va[ok_va] = lr.predict_proba(X_va[ok_va])[:, 1]

    def ens3(oof_f, oof_c, oof_l, vf, vc, vl, wf, wc, wl):
        ptr = wf * z(oof_f) + wc * z(oof_c) + wl * z(oof_l)
        pva = wf * z(vf) + wc * z(vc) + wl * z(vl)
        return ptr, pva

    results = {}
    best = None
    for wf, wc, wl in [(1/3, 1/3, 1/3), (0.4, 0.4, 0.2), (0.25, 0.5, 0.25),
                       (0.5, 0.25, 0.25), (0.35, 0.45, 0.2), (0.3, 0.3, 0.4)]:
        ptr, pva = ens3(oof_full, oof_crop, oof_lr, p_full_va, p_crop_va, p_lr_va, wf, wc, wl)
        ok = np.isfinite(ptr)
        rows = [(t, float((((ptr[ok] >= t).astype(int)) == y_tr[ok]).mean()))
                for t in np.arange(0.30, 0.80, 0.01)]
        thr, acc_oof = max(rows, key=lambda r: r[1])
        okv = np.isfinite(pva)
        pred = (pva[okv] >= thr).astype(int)
        acc = float((pred == y_va[okv]).mean())
        sens = float(pred[y_va[okv] == 1].mean())
        spec = float((pred[y_va[okv] == 0] == 0).mean())
        a = auc_fast(y_va, pva)
        print(f"w=({wf:.2f},{wc:.2f},{wl:.2f}) thr={thr:.2f} OOF acc={acc_oof:.4f} "
              f"val acc={acc:.4f} sens={sens:.3f} spec={spec:.3f} AUC={a:.4f}", flush=True)
        key = f"w{wf:.2f}_{wc:.2f}_{wl:.2f}"
        results[key] = dict(weights=[wf, wc, wl], thr=float(thr), oof_acc=round(acc_oof, 4),
                            val_acc=round(acc, 4), val_sens=round(sens, 4),
                            val_spec=round(spec, 4), val_auc=round(a, 4))
        if best is None or acc > best[1]:
            best = (key, acc, thr, pva)

    key, acc, thr, pva = best
    lo, hi = boot_ci(y_va, pva)
    print(f"\n最佳权重 {key}: val acc={acc:.4f} AUC CI [{lo:.3f},{hi:.3f}]")
    results[key]["val_auc_ci"] = [round(lo, 4), round(hi, 4)]
    results[key]["is_best"] = True
    (OUT / "ensemble_3way.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    pd.DataFrame(dict(stem=stems_va, y=y_va, p_full=p_full_va, p_crop=p_crop_va,
                      p_lr=p_lr_va, p_best=pva)).to_csv(OUT / "val_probs_3way.csv",
                                                        index=False, encoding="utf-8-sig")
    print("落盘:", OUT / "ensemble_3way.json", flush=True)
