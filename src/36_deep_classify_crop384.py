# -*- coding: utf-8 -*-
"""36_deep_classify_crop384.py — 深度分类 v3：病灶裁剪 384px ResNet50、25 epoch、mixup、4 向 TTA。

协议不变：5 折 OOF 选阈值（train 折外），val 只套用。OOF/val 概率全部落盘供集成。
输出 outputs/deep_classify/deep_results_crop384.json + oof_probs_crop384.csv。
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
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from configs.config import RANDOM_SEED  # noqa: E402

OUT = PROJECT_ROOT / "outputs" / "deep_classify"
CROPS = OUT / "crops"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 384
EPOCHS = 25
BATCH = 16
N_FOLDS = 5
MIXUP_ALPHA = 0.2
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Resize((416, 416)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation((90, 90)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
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
    def __init__(self, stems, tf, split):
        self.stems, self.tf, self.split = list(stems), tf, split

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        im = Image.open(CROPS / self.split / f"{self.stems[i]}.jpg").convert("RGB")
        return self.tf(im), int(i)


@torch.no_grad()
def predict(model, ds, bs=32):
    """4 向 TTA：恒等 / 水平翻转 / 垂直翻转 / 旋转 180。"""
    model.eval()
    dl = DataLoader(ds, batch_size=bs, num_workers=2)
    out = torch.zeros(len(ds))
    seen = 0
    for x, idx in dl:
        idx = idx.long()
        acc = torch.zeros(len(idx))
        with torch.autocast("cuda"):
            acc += torch.sigmoid(model(x.to(DEV)).squeeze(1).float()).cpu()
            acc += torch.sigmoid(model(torch.flip(x, [3]).to(DEV)).squeeze(1).float()).cpu()
            acc += torch.sigmoid(model(torch.flip(x, [2]).to(DEV)).squeeze(1).float()).cpu()
            acc += torch.sigmoid(model(torch.rot90(x, 2, [2, 3]).to(DEV)).squeeze(1).float()).cpu()
        out[idx] = acc / 4
        seen += len(idx)
    return out.numpy()


def train_one_fold(tr_stems, tr_y, epochs=EPOCHS):
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(2048, 1)
    model = model.to(DEV)
    pos_w = torch.tensor([(tr_y == 0).sum() / max((tr_y == 1).sum(), 1)],
                         dtype=torch.float32, device=DEV)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=1e-4, total_steps=epochs * ((len(tr_stems) + BATCH - 1) // BATCH))
    ds = CropDS(tr_stems, train_tf, "train")
    ys_t = torch.tensor(tr_y, dtype=torch.float32)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=4,
                    persistent_workers=True, drop_last=False)
    rng = np.random.default_rng(RANDOM_SEED)
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, idx in dl:
            y = ys_t[idx].to(DEV)
            # mixup
            lam = float(rng.beta(MIXUP_ALPHA, MIXUP_ALPHA)) if MIXUP_ALPHA > 0 else 1.0
            perm = torch.randperm(len(idx), device=DEV)
            x = lam * x.to(DEV) + (1 - lam) * x.to(DEV)[perm]
            y = lam * y + (1 - lam) * y[perm]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                loss = crit(model(x).squeeze(1).float(), y)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(idx)
        print(f"    ep{ep + 1}/{epochs} loss={tot / len(ds):.4f}", flush=True)
    return model


def auc_fast(y, p):
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    n1, n0 = int(y.sum()), int((y == 0).sum())
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


if __name__ == "__main__":
    torch.manual_seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)
    df = pd.read_csv(PROJECT_ROOT / "outputs" / "abcd_classify_dataset.csv")
    tr = df[df.split == "train"].reset_index(drop=True)
    va = df[df.split == "val"].reset_index(drop=True)
    y_tr = tr.y.values.astype(int)
    y_va = va.y.values.astype(int)
    print(f"train n={len(tr)} 恶性={int(y_tr.sum())} | val n={len(va)} 恶性={int(y_va.sum())}", flush=True)

    from sklearn.model_selection import StratifiedKFold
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
        torch.save(model.state_dict(), OUT / f"resnet50crop384_fold{k}.pt")
        del model
        torch.cuda.empty_cache()

    p_cnn_tr, p_cnn_va = oof, val_prob_sum / N_FOLDS
    auc_oof = auc_fast(y_tr, p_cnn_tr)
    auc_va = auc_fast(y_va, p_cnn_va)
    print(f"\nCNN(crop384) OOF AUC={auc_oof:.4f} | val AUC={auc_va:.4f}", flush=True)

    ok = np.isfinite(p_cnn_tr)
    rows = [(round(float(t), 2), float((((p_cnn_tr[ok] >= t).astype(int)) == y_tr[ok]).mean()))
            for t in np.arange(0.20, 0.85, 0.01)]
    THR_BEST = max(rows, key=lambda r: r[1])[0]
    okv = np.isfinite(p_cnn_va)
    pred = (p_cnn_va[okv] >= THR_BEST).astype(int)
    acc = float((pred == y_va[okv]).mean())
    sens = float(pred[y_va[okv] == 1].mean())
    spec = float((pred[y_va[okv] == 0] == 0).mean())
    print(f"OOF 阈值 thr={THR_BEST} → val acc={acc:.4f} sens={sens:.3f} spec={spec:.3f}")

    res = dict(input="lesion_crop_resnet50_384_mixup", epochs=EPOCHS,
               cnn=dict(oof_auc=round(auc_oof, 4), val_auc=round(auc_va, 4), thr=THR_BEST,
                        val_acc=round(acc, 4), val_sens=round(sens, 4), val_spec=round(spec, 4),
                        fold_aucs=[round(a, 4) for a in fold_aucs]))
    (OUT / "deep_results_crop384.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")
    pd.DataFrame(dict(stem=tr.stem.values, y=y_tr, oof=p_cnn_tr)) \
        .to_csv(OUT / "oof_probs_crop384.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dict(stem=va.stem.values, y=y_va, p_cnn=p_cnn_va)) \
        .to_csv(OUT / "val_probs_crop384.csv", index=False, encoding="utf-8-sig")
    print("落盘: deep_results_crop384.json / oof_probs_crop384.csv / val_probs_crop384.csv", flush=True)
