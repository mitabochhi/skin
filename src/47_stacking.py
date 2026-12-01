# -*- coding: utf-8 -*-
"""47_stacking.py — OOF stacking：在 train OOF 上交叉拟合 LR 元模型，val 只套用一次。

只在 OOF 上选 C / 阈值，val 不参与任何选择。
输出 outputs/deep_classify/stacking.json + stacking_val_probs.csv。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from configs.config import RANDOM_SEED  # noqa: E402

OUT = PROJECT_ROOT / "outputs" / "deep_classify"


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


if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    tr_old = pd.read_csv(OUT / "oof_probs_final2.csv")
    va_old = pd.read_csv(OUT / "val_probs_final2.csv")
    names = ["full18", "crop50", "crop384", "crop224L", "full224L", "lr"]
    streams_tr = {k: tr_old[f"oof_{k}"].values.copy() for k in names}
    streams_va = {k: va_old[f"p_{k}"].values.copy() for k in names}
    for tag in ["convnext", "effnet", "crop224L_s2"]:
        if not ((OUT / f"oof_probs_{tag}.csv").exists() and (OUT / f"val_probs_{tag}.csv").exists()):
            continue
        tr_new = pd.read_csv(OUT / f"oof_probs_{tag}.csv")
        va_new = pd.read_csv(OUT / f"val_probs_{tag}.csv")
        names.append(tag)
        streams_tr[tag] = tr_new["oof"].values.copy()
        streams_va[tag] = va_new["p_cnn"].values.copy()

    y_tr = tr_old.y.values.astype(int); y_va = va_old.y.values.astype(int)
    X_tr = np.column_stack([z(streams_tr[k]) for k in names])
    X_va = np.column_stack([z(streams_va[k]) for k in names])
    ok_tr = np.isfinite(X_tr).all(axis=1); ok_va = np.isfinite(X_va).all(axis=1)
    Xtr, ytr = X_tr[ok_tr], y_tr[ok_tr]
    print(f"OOF 齐全 {len(ytr)}/{len(y_tr)} | val 齐全 {ok_va.sum()}/{len(y_va)} | 流数 {len(names)}", flush=True)

    Cs = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED)

    def crossfit(C):
        poof = np.zeros(len(ytr))
        for fit, oof in skf.split(Xtr, ytr):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
            m.fit(Xtr[fit], ytr[fit])
            poof[oof] = m.predict_proba(Xtr[oof])[:, 1]
        return poof

    best_C, best_auc = None, -1
    for C in Cs:
        p = crossfit(C)
        a = auc_fast(ytr, p)
        print(f"  C={C}: crossfit OOF AUC={a:.4f}", flush=True)
        if a > best_auc:
            best_C, best_auc = C, a

    p_oof = crossfit(best_C)
    meta = make_pipeline(StandardScaler(), LogisticRegression(C=best_C, max_iter=2000))
    meta.fit(Xtr, ytr)
    p_va_full = np.full(len(y_va), np.nan)
    p_va_full[ok_va] = meta.predict_proba(X_va[ok_va])[:, 1]

    thrs = np.arange(0.20, 0.81, 0.01)
    # 阈值规则：OOF 预测正例率对齐 train 先验（不碰 val 标签）
    thr = min((float(t) for t in thrs), key=lambda t: abs(float((p_oof >= t).mean()) - ytr.mean()))
    acc_oof = float((((p_oof >= thr).astype(int)) == ytr).mean())
    acc = float((((p_va_full[ok_va] >= thr).astype(int)) == y_va[ok_va]).mean())
    pred = (p_va_full[ok_va] >= thr).astype(int)
    sens = float(pred[y_va[ok_va] == 1].mean())
    spec = float((pred[y_va[ok_va] == 0] == 0).mean())
    a_va = auc_fast(y_va[ok_va], p_va_full[ok_va])
    print(f"\nstacking C={best_C} OOF AUC={best_auc:.4f} | thr={thr:.2f} OOF acc={acc_oof:.4f}")
    print(f"val acc={acc:.4f} sens={sens:.3f} spec={spec:.3f} AUC={a_va:.4f}")
    res = dict(C=best_C, streams=names, thr=float(thr), threshold_rule="OOF 预测正例率对齐 train 先验（val 不参与）",
               oof_auc=round(best_auc, 4), oof_acc=round(acc_oof, 4),
               val_n=int(ok_va.sum()), val_acc=round(acc, 4), val_sens=round(sens, 4),
               val_spec=round(spec, 4), val_auc=round(a_va, 4),
               val_predicted_positive=int((p_va_full[ok_va] >= thr).sum()),
               val_true_positive=int((y_va[ok_va] == 1).sum()))
    (OUT / "stacking.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(dict(stem=va_old.stem.values, y=y_va, p_stack=p_va_full)) \
        .to_csv(OUT / "stacking_val_probs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dict(stem=tr_old.stem.values[ok_tr], y=ytr, p_stack=p_oof)) \
        .to_csv(OUT / "stacking_oof_probs.csv", index=False, encoding="utf-8-sig")
    print("落盘: stacking.json / stacking_val_probs.csv", flush=True)
