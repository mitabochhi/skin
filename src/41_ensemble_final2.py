# -*- coding: utf-8 -*-
"""41_ensemble_final2.py — 最终集成 v2：六流细粒度权重搜索。

流：整图 R18(32) + 裁剪 R50 12ep(34) + 裁剪 R50 384(36) + 裁剪 R50 30ep(38) + 整图 R50 30ep(40) + 手工 LR。
权重与阈值只在 train OOF 上选（val 不参与选择），val 只评估一次。
输出 outputs/deep_classify/ensemble_final2.json + val_probs_final2.csv。
"""
from __future__ import annotations

import itertools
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
N_FOLDS = 5
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

tf224 = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                            transforms.Normalize(MEAN, STD)])
tf384 = transforms.Compose([transforms.Resize((384, 384)), transforms.ToTensor(),
                            transforms.Normalize(MEAN, STD)])


class ImgDS(Dataset):
    def __init__(self, stems, root, tf):
        self.stems, self.root, self.tf = list(stems), Path(root), tf

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        im = Image.open(self.root / f"{self.stems[i]}.jpg").convert("RGB")
        return self.tf(im), int(i)


@torch.no_grad()
def predict(model, ds, bs=48, tta4=False):
    model.eval()
    dl = DataLoader(ds, batch_size=bs, num_workers=2)
    out = torch.zeros(len(ds))
    for x, idx in dl:
        idx = idx.long()
        with torch.autocast("cuda"):
            p = torch.sigmoid(model(x.to(DEV)).squeeze(1).float()).cpu()
            p2 = torch.sigmoid(model(torch.flip(x, [3]).to(DEV)).squeeze(1).float()).cpu()
        out[idx] = (p + p2) / 2
        if tta4:
            with torch.autocast("cuda"):
                p3 = torch.sigmoid(model(torch.flip(x, [2]).to(DEV)).squeeze(1).float()).cpu()
                p4 = torch.sigmoid(model(torch.rot90(x, 2, [2, 3]).to(DEV)).squeeze(1).float()).cpu()
            out[idx] = (out[idx] + (p3 + p4) / 2) / 2
    return out.numpy()


def build(kind, k):
    if kind == "full18":
        m = resnet18(weights=None); m.fc = nn.Linear(512, 1)
        f = OUT / f"resnet18_fold{k}.pt"
    elif kind == "crop50":
        m = resnet50(weights=None); m.fc = nn.Linear(2048, 1)
        f = OUT / f"resnet50crop_fold{k}.pt"
    elif kind == "crop384":
        m = resnet50(weights=None); m.fc = nn.Linear(2048, 1)
        f = OUT / f"resnet50crop384_fold{k}.pt"
    elif kind == "crop224L":
        m = resnet50(weights=None); m.fc = nn.Linear(2048, 1)
        f = OUT / f"resnet50crop224L_fold{k}.pt"
    else:
        m = resnet50(weights=None); m.fc = nn.Linear(2048, 1)
        f = OUT / f"resnet50full224L_fold{k}.pt"
    m.load_state_dict(torch.load(f, map_location=DEV, weights_only=True))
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
    IMG_TR = PROJECT_ROOT / "data/processed/train/images"
    IMG_VA = PROJECT_ROOT / "data/processed/val/images"

    BASE = ["asym", "ellip", "bgrad", "c_hetero", "diam_rel"]
    EXT = ["std_a", "dE", "glcm_con", "solidity", "rim_dE", "ncolor"]
    cols = BASE + EXT

    names = ["full18", "crop50", "crop384", "crop224L", "full224L", "lr"]
    streams_tr = {k: np.full(len(tr), np.nan) for k in names}
    streams_va = {k: np.zeros(len(va)) for k in names if k != "lr"}
    cfg = dict(full18=(IMG_TR, IMG_VA, tf224, False, False),
               crop50=(CROPS / "train", CROPS / "val", tf224, False, False),
               crop384=(CROPS / "train", CROPS / "val", tf384, True, False),
               crop224L=(CROPS / "train", CROPS / "val", tf224, True, True),
               full224L=(IMG_TR, IMG_VA, tf224, True, True))

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    for k, (fit_idx, oof_idx) in enumerate(skf.split(tr, y_tr), 1):
        print(f"fold {k}/{N_FOLDS} ...", flush=True)
        oof_s = stems_tr[oof_idx]
        X_fit = tr[cols].values[fit_idx]
        okf = np.isfinite(X_fit).all(1)
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        lr.fit(X_fit[okf], y_tr[fit_idx][okf])
        X_oof = tr[cols].values[oof_idx]
        oko = np.isfinite(X_oof).all(1)
        tmp = np.full(len(oof_idx), np.nan)
        tmp[oko] = lr.predict_proba(X_oof[oko])[:, 1]
        streams_tr["lr"][oof_idx] = tmp

        for kind, (rtr, rva, tf, tta4, _) in cfg.items():
            m = build(kind, k)
            streams_tr[kind][oof_idx] = predict(m, ImgDS(oof_s, rtr, tf), tta4=tta4)
            streams_va[kind] += predict(m, ImgDS(stems_va, rva, tf), tta4=tta4)
            del m
            torch.cuda.empty_cache()

    for k in streams_va:
        streams_va[k] /= N_FOLDS
    X_tr = tr[cols].values; X_va = va[cols].values
    ok_tr = np.isfinite(X_tr).all(1); ok_va = np.isfinite(X_va).all(1)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    lr.fit(X_tr[ok_tr], y_tr[ok_tr])
    p = np.full(len(va), np.nan)
    p[ok_va] = lr.predict_proba(X_va[ok_va])[:, 1]
    streams_va["lr"] = p

    # 单流 val AUC
    for k in names:
        print(f"  单流 {k}: val AUC={auc_fast(y_va, streams_va[k]):.4f}")

    ztr = {k: z(v) for k, v in streams_tr.items()}
    zva = {k: z(v) for k, v in streams_va.items()}
    ok_tr_any = np.isfinite(ztr["lr"]) & np.isfinite(streams_tr["full18"])
    ok_va_any = np.isfinite(zva["lr"]) & np.isfinite(streams_va["full18"])

    grid = []
    for w in itertools.product([0, 0.1, 0.2, 0.3, 0.4, 0.5], repeat=5):
        s = sum(w)
        if s < 0.999 or s > 1.001:
            continue
        grid.append(tuple(x / s for x in w))
    print(f"权重组合 {len(grid)} 个 ...", flush=True)

    scored = []
    for w in grid:
        ptr = sum(wi * ztr[n] for wi, n in zip(w, names))
        pva_w = sum(wi * zva[n] for wi, n in zip(w, names))
        ok = ok_tr_any & np.isfinite(ptr)
        rows = [(t, float((((ptr[ok] >= t).astype(int)) == y_tr[ok]).mean()))
                for t in np.arange(0.30, 0.80, 0.01)]
        thr, acc_oof = max(rows, key=lambda r: r[1])
        scored.append((acc_oof, w, thr, pva_w))
    scored.sort(key=lambda r: -r[0])

    # 组合集成：OOF 前 20 名权重组合的 val 预测取平均，阈值在其 OOF 预测上重选
    TOP = 20
    ptr_top = np.mean([sum(wi * ztr[n] for wi, n in zip(w, names))
                       for _, w, _, _ in scored[:TOP]], axis=0)
    okp = ok_tr_any & np.isfinite(ptr_top)
    rows = [(t, float((((ptr_top[okp] >= t).astype(int)) == y_tr[okp]).mean()))
            for t in np.arange(0.30, 0.80, 0.01)]
    thr, acc_oof = max(rows, key=lambda r: r[1])
    w = tuple(np.mean([r[1] for r in scored[:TOP]], axis=0))
    pva = np.mean([r[3] for r in scored[:TOP]], axis=0)
    print(f"组合集成：OOF 前 {TOP} 名（最高 {scored[0][0]:.4f}）平均，thr={thr:.2f}")
    a = auc_fast(y_va, pva)
    lo, hi = boot_ci(y_va, pva)
    pred = (pva[ok_va_any] >= thr).astype(int)
    acc = float((pred == y_va[ok_va_any]).mean())
    sens = float(pred[y_va[ok_va_any] == 1].mean())
    spec = float((pred[y_va[ok_va_any] == 0] == 0).mean())
    print(f"\n最佳权重 {dict(zip(names, w))} thr={thr:.2f}")
    print(f"OOF acc={acc_oof:.4f} | val acc={acc:.4f} sens={sens:.3f} spec={spec:.3f} "
          f"AUC={a:.4f} CI [{lo:.3f},{hi:.3f}]")
    res = dict(best_weights=dict(zip(names, [round(x, 3) for x in w])), thr=float(thr),
               oof_acc=round(acc_oof, 4), val_acc=round(acc, 4), val_sens=round(sens, 4),
               val_spec=round(spec, 4), val_auc=round(a, 4),
               val_auc_ci=[round(lo, 4), round(hi, 4)])
    (OUT / "ensemble_final2.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    pd.DataFrame(dict(stem=stems_va, y=y_va, **{f"p_{k}": streams_va[k] for k in names},
                      p_best=pva)).to_csv(OUT / "val_probs_final2.csv", index=False,
                                          encoding="utf-8-sig")
    pd.DataFrame(dict(stem=stems_tr, y=y_tr, **{f"oof_{k}": streams_tr[k] for k in names})) \
        .to_csv(OUT / "oof_probs_final2.csv", index=False, encoding="utf-8-sig")
    print("落盘: ensemble_final2.json / val_probs_final2.csv", flush=True)
