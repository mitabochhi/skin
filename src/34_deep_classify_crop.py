# -*- coding: utf-8 -*-
"""34_deep_classify_crop.py — 深度分类 v2：病灶裁剪输入（ResNet50）。

与 32 号同协议（5 折 OOF 选阈值，val 只套用），输入换成 33 号的病灶裁剪图。
输出 outputs/deep_classify/deep_results_crop.json。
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
from torchvision.models import resnet50, ResNet50_Weights

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from configs.config import RANDOM_SEED  # noqa: E402

OUT = PROJECT_ROOT / "outputs" / "deep_classify"
CROPS = OUT / "crops"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224
EPOCHS = 12
BATCH = 24
N_FOLDS = 5
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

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


class CropDS(Dataset):
    """病灶裁剪图；__getitem__ 返回 (图, 索引)。"""

    def __init__(self, stems, tf, split):
        self.stems, self.tf, self.split = list(stems), tf, split

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        im = Image.open(CROPS / self.split / f"{self.stems[i]}.jpg").convert("RGB")
        return self.tf(im), int(i)


@torch.no_grad()
def predict(model, ds, bs=64):
    model.eval()
    dl = DataLoader(ds, batch_size=bs, num_workers=2)
    out = torch.zeros(len(ds))
    for x, idx in dl:
        idx = idx.long()
        with torch.autocast("cuda"):
            logit = model(x.to(DEV)).squeeze(1).float()
        p = torch.sigmoid(logit).cpu()
        out[idx] = p
        with torch.autocast("cuda"):
            logit_t = model(torch.flip(x, dims=[3]).to(DEV)).squeeze(1).float()
        out[idx] = (out[idx] + torch.sigmoid(logit_t).cpu()) / 2
    return out.numpy()


def train_one_fold(tr_stems, tr_y, epochs=EPOCHS):
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(2048, 1)
    model = model.to(DEV)
    pos_w = torch.tensor([(tr_y == 0).sum() / max((tr_y == 1).sum(), 1)],
                         dtype=torch.float32, device=DEV)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ds = CropDS(tr_stems, train_tf, "train")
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
    # 缺裁剪图的回退到整图
    missing_tr = [s for s in tr.stem if not (CROPS / "train" / f"{s}.jpg").exists()]
    missing_va = [s for s in va.stem if not (CROPS / "val" / f"{s}.jpg").exists()]
    if missing_tr or missing_va:
        from shutil import copyfile
        for s in missing_tr:
            copyfile(PROJECT_ROOT / "data/processed/train/images" / f"{s}.jpg",
                     CROPS / "train" / f"{s}.jpg")
        for s in missing_va:
            copyfile(PROJECT_ROOT / "data/processed/val/images" / f"{s}.jpg",
                     CROPS / "val" / f"{s}.jpg")
    print(f"train n={len(tr)} 恶性={int(y_tr.sum())} | val n={len(va)} 恶性={int(va.y.sum())}"
          f" | 回退整图 {len(missing_tr)}/{len(missing_va)}", flush=True)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    oof = np.full(len(tr), np.nan)
    val_prob_sum = np.zeros(len(va))
    fold_aucs = []
    for k, (fit_idx, oof_idx) in enumerate(skf.split(tr, y_tr), 1):
        print(f"-- fold {k}/{N_FOLDS} --", flush=True)
        model = train_one_fold(tr.stem.values[fit_idx], y_tr[fit_idx])
        oof_s = tr.stem.values[oof_idx]
        poof = predict(model, CropDS(oof_s, eval_tf, "train"))
        oof[oof_idx] = poof
        fa = auc_fast(y_tr[oof_idx], poof); fold_aucs.append(fa)
        print(f"    fold OOF AUC={fa:.4f}", flush=True)
        val_prob_sum += predict(model, CropDS(va.stem.values, eval_tf, "val"))
        torch.save(model.state_dict(), OUT / f"resnet50crop_fold{k}.pt")
        del model
        torch.cuda.empty_cache()

    p_cnn_tr, p_cnn_va = oof, val_prob_sum / N_FOLDS
    y_va = va.y.values.astype(int)
    auc_oof = auc_fast(y_tr, p_cnn_tr)
    auc_va = auc_fast(y_va, p_cnn_va)
    print(f"\nCNN(crop) OOF AUC={auc_oof:.4f} | val AUC={auc_va:.4f}", flush=True)

    rows = []
    ok = np.isfinite(p_cnn_tr)
    for thr in np.arange(0.20, 0.85, 0.01):
        pred = (p_cnn_tr[ok] >= thr).astype(int)
        rows.append((round(float(thr), 2), float((pred == y_tr[ok]).mean())))
    THR_BEST = max(rows, key=lambda r: r[1])[0]
    pred_va = (p_cnn_va >= THR_BEST).astype(int)
    okv = np.isfinite(p_cnn_va)
    acc_va = float((pred_va[okv] == y_va[okv]).mean())
    sens = float(pred_va[okv][y_va[okv] == 1].mean())
    spec = float((pred_va[okv][y_va[okv] == 0] == 0).mean())
    print(f"OOF 最高正确率阈值 thr={THR_BEST}")
    print(f"val acc={acc_va:.4f} sens={sens:.3f} spec={spec:.3f}", flush=True)

    # ---- 手工特征 11 维 LR 集成 ----
    BASE = ["asym", "ellip", "bgrad", "c_hetero", "diam_rel"]
    EXT = ["std_a", "dE", "glcm_con", "solidity", "rim_dE", "ncolor"]
    cols = BASE + EXT
    X_tr = tr[cols].values; X_va = va[cols].values
    ok_tr = np.isfinite(X_tr).all(1); okv2 = np.isfinite(X_va).all(1)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    lr.fit(X_tr[ok_tr], y_tr[ok_tr])
    p_lr_tr = np.full(len(tr), np.nan); p_lr_tr[ok_tr] = lr.predict_proba(X_tr[ok_tr])[:, 1]
    p_lr_va = np.full(len(va), np.nan); p_lr_va[okv2] = lr.predict_proba(X_va[okv2])[:, 1]

    def z(p):
        m, s = np.nanmean(p), np.nanstd(p)
        q = (p - m) / s; q[~np.isfinite(p)] = np.nan
        return 1 / (1 + np.exp(-q))

    p_ens_tr = (z(p_cnn_tr) + z(p_lr_tr)) / 2
    p_ens_va = (z(p_cnn_va) + z(p_lr_va)) / 2
    rows2 = []
    oke = np.isfinite(p_ens_tr)
    for thr in np.arange(0.20, 0.85, 0.01):
        rows2.append((round(float(thr), 2), float((((p_ens_tr[oke] >= thr).astype(int)) == y_tr[oke]).mean())))
    thr_ens = max(rows2, key=lambda r: r[1])[0]
    okev = np.isfinite(p_ens_va)
    pred_e = (p_ens_va[okev] >= thr_ens).astype(int)
    acc_ens = float((pred_e == y_va[okev]).mean())
    sens_e = float(pred_e[y_va[okev] == 1].mean())
    spec_e = float((pred_e[y_va[okev] == 0] == 0).mean())
    auc_ens = auc_fast(y_va, p_ens_va)
    print(f"\n集成(crop CNN+11维LR) thr={thr_ens}: val acc={acc_ens:.4f} sens={sens_e:.3f} spec={spec_e:.3f} AUC={auc_ens:.4f}")

    lo, hi = boot_ci(y_va, p_cnn_va)
    lo2, hi2 = boot_ci(y_va, p_ens_va)
    print(f"val AUC 95%CI: crop CNN [{lo:.3f},{hi:.3f}] | 集成 [{lo2:.3f},{hi2:.3f}]")

    res = dict(n_train=len(tr), n_val=len(va), input="lesion_crop_resnet50",
               cnn=dict(oof_auc=round(auc_oof, 4), val_auc=round(auc_va, 4),
                        val_auc_ci=[round(lo, 4), round(hi, 4)], thr=THR_BEST,
                        val_acc=round(acc_va, 4), val_sens=round(sens, 4),
                        val_spec=round(spec, 4),
                        fold_aucs=[round(a, 4) for a in fold_aucs]),
               ensemble=dict(thr=thr_ens, val_acc=round(acc_ens, 4),
                             val_sens=round(sens_e, 4), val_spec=round(spec_e, 4),
                             val_auc=round(auc_ens, 4),
                             val_auc_ci=[round(lo2, 4), round(hi2, 4)]))
    (OUT / "deep_results_crop.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    pd.DataFrame(dict(stem=va.stem.values, y=y_va, p_cnn=p_cnn_va, p_ens=p_ens_va)) \
        .to_csv(OUT / "val_probs_crop.csv", index=False, encoding="utf-8-sig")
    print("\n落盘:", OUT / "deep_results_crop.json", flush=True)
