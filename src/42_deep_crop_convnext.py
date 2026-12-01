# -*- coding: utf-8 -*-
"""42_deep_crop_convnext.py — 深度分类 v5：病灶裁剪 224px ConvNeXt-Tiny，30 epoch，4 向 TTA。

协议与 38 号一致：5 折 OOF 选阈值，val 只套用。
输出 outputs/deep_classify/deep_results_convnext.json + oof/val probs。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from configs.config import RANDOM_SEED  # noqa: E402

OUT = PROJECT_ROOT / "outputs" / "deep_classify"
CROPS = OUT / "crops"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224
EPOCHS = 30
BATCH = 32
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
    def __init__(self, stems, tf, split):
        self.stems, self.tf, self.split = list(stems), tf, split

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        from PIL import Image
        im = Image.open(CROPS / self.split / f"{self.stems[i]}.jpg").convert("RGB")
        return self.tf(im), int(i)


@torch.no_grad()
def predict(model, ds, bs=48):
    """4 向 TTA：恒等 / 水平翻转 / 垂直翻转 / 旋转 180。"""
    model.eval()
    dl = DataLoader(ds, batch_size=bs, num_workers=2)
    out = torch.zeros(len(ds))
    for x, idx in dl:
        idx = idx.long()
        acc = torch.zeros(len(idx))
        with torch.autocast("cuda"):
            acc += torch.sigmoid(model(x.to(DEV)).squeeze(1).float()).cpu()
            acc += torch.sigmoid(model(torch.flip(x, [3]).to(DEV)).squeeze(1).float()).cpu()
            acc += torch.sigmoid(model(torch.flip(x, [2]).to(DEV)).squeeze(1).float()).cpu()
            acc += torch.sigmoid(model(torch.rot90(x, 2, [2, 3]).to(DEV)).squeeze(1).float()).cpu()
        out[idx] = acc / 4
    return out.numpy()


def train_one_fold(tr_stems, tr_y, epochs=EPOCHS):
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    model.classifier[2] = nn.Linear(768, 1)
    model = model.to(DEV)
    pos_w = torch.tensor([(tr_y == 0).sum() / max((tr_y == 1).sum(), 1)],
                         dtype=torch.float32, device=DEV)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    n_iters = epochs * ((len(tr_stems) + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-4, total_steps=n_iters)
    ds = CropDS(tr_stems, train_tf, "train")
    ys_t = torch.tensor(tr_y, dtype=torch.float32)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=4,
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
        torch.save(model.state_dict(), OUT / f"convnext_tiny_crop_fold{k}.pt")
        del model
        torch.cuda.empty_cache()

    p_tr, p_va = oof, val_prob_sum / N_FOLDS
    auc_oof = auc_fast(y_tr, p_tr)
    auc_va = auc_fast(y_va, p_va)
    print(f"\nConvNeXt-Tiny(crop224) OOF AUC={auc_oof:.4f} | val AUC={auc_va:.4f}", flush=True)

    ok = np.isfinite(p_tr)
    rows = [(round(float(t), 2), float((((p_tr[ok] >= t).astype(int)) == y_tr[ok]).mean()))
            for t in np.arange(0.20, 0.85, 0.01)]
    THR_BEST = max(rows, key=lambda r: r[1])[0]
    okv = np.isfinite(p_va)
    pred = (p_va[okv] >= THR_BEST).astype(int)
    acc = float((pred == y_va[okv]).mean())
    sens = float(pred[y_va[okv] == 1].mean())
    spec = float((pred[y_va[okv] == 0] == 0).mean())
    print(f"OOF 阈值 thr={THR_BEST} → val acc={acc:.4f} sens={sens:.3f} spec={spec:.3f}")

    res = dict(input="lesion_crop_convnext_tiny_224_30ep", epochs=EPOCHS,
               cnn=dict(oof_auc=round(auc_oof, 4), val_auc=round(auc_va, 4), thr=THR_BEST,
                        val_acc=round(acc, 4), val_sens=round(sens, 4), val_spec=round(spec, 4),
                        fold_aucs=[round(a, 4) for a in fold_aucs]))
    (OUT / "deep_results_convnext.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    pd.DataFrame(dict(stem=tr.stem.values, y=y_tr, oof=p_tr)) \
        .to_csv(OUT / "oof_probs_convnext.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dict(stem=va.stem.values, y=y_va, p_cnn=p_va)) \
        .to_csv(OUT / "val_probs_convnext.csv", index=False, encoding="utf-8-sig")
    print("落盘: deep_results_convnext.json / oof+val probs", flush=True)
