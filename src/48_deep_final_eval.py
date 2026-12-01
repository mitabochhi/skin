# -*- coding: utf-8 -*-
"""48_deep_final_eval.py — 深度分类最终评估：stacking + OOF 先验匹配阈值。

流：所有已落盘的 CNN 流（不含 lr 手工特征，保证 val 485 张全覆盖）。
只在 OOF 上交叉拟合 LR / 选 C / 定阈值；val 只套用一次。
输出 outputs/deep_classify/final_evaluation.json + final_val_probs.csv + final_confusion.csv。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from configs.config import RANDOM_SEED  # noqa: E402

OUT = PROJECT_ROOT / "outputs" / "deep_classify"


def auc_fast(y, p):
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    n1, n0 = int(y.sum()), int((y == 0).sum())
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_ci_acc(y, pred, B=2000, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        vals.append(float((pred[idx] == y[idx]).mean()))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def boot_ci_auc(y, p, B=2000, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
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
    base_tr = pd.read_csv(OUT / "oof_probs_final2.csv")
    base_va = pd.read_csv(OUT / "val_probs_final2.csv")
    y_tr = base_tr.y.values.astype(int); y_va = base_va.y.values.astype(int)

    streams = {}
    for k in ["full18", "crop50", "crop384", "crop224L", "full224L"]:
        streams[k] = (base_tr[f"oof_{k}"].values, base_va[f"p_{k}"].values)
    # convnexts 单流 val AUC 0.8282（最弱），纳入后 OOF acc 0.8468→0.8433 下降，按 OOF 选优规则排除
    for tag in ["convnext", "effnet", "effnetm", "crop224L_s2"]:
        p_tr = OUT / f"oof_probs_{tag}.csv"; p_va = OUT / f"val_probs_{tag}.csv"
        if not (p_tr.exists() and p_va.exists()):
            print(f"  跳过缺失流 {tag}", flush=True)
            continue
        a = pd.read_csv(p_tr); b = pd.read_csv(p_va)
        assert (a.stem.values == base_tr.stem.values).all() and (b.stem.values == base_va.stem.values).all()
        streams[tag] = (a["oof"].values, b["p_cnn"].values)

    names = list(streams)
    print(f"纳入流 ({len(names)}): {names}", flush=True)
    Xtr = np.column_stack([(streams[k][0] - np.nanmean(streams[k][0])) / np.nanstd(streams[k][0]) for k in names])
    Xva = np.column_stack([(streams[k][1] - np.nanmean(streams[k][1])) / np.nanstd(streams[k][1]) for k in names])
    assert np.isfinite(Xtr).all() and np.isfinite(Xva).all(), "CNN 流概率存在缺失"
    print(f"train n={len(y_tr)} 恶性={int(y_tr.sum())} | val n={len(y_va)} 恶性={int(y_va.sum())}", flush=True)

    skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED)
    Cs = [0.003, 0.01, 0.03, 0.1, 0.3]
    best_C, best_key, best_auc = None, -1, -1
    p_oofs = {}
    for C in Cs:
        p = np.zeros(len(y_tr))
        for fit, oof in skf.split(Xtr, y_tr):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
            m.fit(Xtr[fit], y_tr[fit])
            p[oof] = m.predict_proba(Xtr[oof])[:, 1]
        p_oofs[C] = p
        a = auc_fast(y_tr, p)
        t = min(np.arange(0.20, 0.81, 0.01),
                key=lambda x: abs(float((p >= x).mean()) - y_tr.mean()))
        acc = float(((p >= t).astype(int) == y_tr).mean())
        print(f"  C={C}: OOF AUC={a:.4f} 先验匹配 thr={t:.2f} acc={acc:.4f}", flush=True)
        if (acc, a) > (best_key, best_auc):
            best_C, best_key, best_auc = C, acc, a

    p_oof = p_oofs[best_C]
    # 阈值：OOF 预测正例率对齐 train 先验（val 不参与）
    thr = min(np.arange(0.20, 0.81, 0.01),
              key=lambda t: abs(float((p_oof >= t).mean()) - y_tr.mean()))
    oof_acc = float(((p_oof >= thr).astype(int) == y_tr).mean())

    meta = make_pipeline(StandardScaler(), LogisticRegression(C=best_C, max_iter=2000))
    meta.fit(Xtr, y_tr)
    p_va = meta.predict_proba(Xva)[:, 1]
    pred = (p_va >= thr).astype(int)
    acc = float((pred == y_va).mean())
    sens = float(pred[y_va == 1].mean()); spec = float((pred[y_va == 0] == 0).mean())
    a_va = auc_fast(y_va, p_va)
    acc_lo, acc_hi = boot_ci_acc(y_va, pred)
    auc_lo, auc_hi = boot_ci_auc(y_va, p_va)
    tn, fp, fn, tp = confusion_matrix(y_va, pred, labels=[0, 1]).ravel()

    print(f"\nstacking C={best_C} | 阈值规则=OOF 正例率对齐 train 先验 | thr={thr:.2f}")
    print(f"OOF AUC={best_auc:.4f} acc={oof_acc:.4f}")
    print(f"val n={len(y_va)} acc={acc:.4f} CI[{acc_lo:.4f},{acc_hi:.4f}] "
          f"sens={sens:.4f} spec={spec:.4f} AUC={a_va:.4f} CI[{auc_lo:.4f},{auc_hi:.4f}]")
    print(f"混淆矩阵 TP={tp} FN={fn} TN={tn} FP={fp}")

    res = dict(streams=names, C=best_C, threshold_rule="OOF 预测正例率对齐 train 先验（val 不参与）",
               thr=float(thr), oof_auc=round(best_auc, 4), oof_acc=round(oof_acc, 4),
               val_n=len(y_va), val_acc=round(acc, 4), val_acc_ci=[round(acc_lo, 4), round(acc_hi, 4)],
               val_sens=round(sens, 4), val_spec=round(spec, 4),
               val_auc=round(a_va, 4), val_auc_ci=[round(auc_lo, 4), round(auc_hi, 4)],
               tp=int(tp), fn=int(fn), tn=int(tn), fp=int(fp))
    (OUT / "final_evaluation.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(dict(stem=base_va.stem.values, y=y_va, p_meta=p_va, pred=pred)) \
        .to_csv(OUT / "final_val_probs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dict(stem=base_tr.stem.values, y=y_tr, p_oof=p_oof)) \
        .to_csv(OUT / "final_oof_probs.csv", index=False, encoding="utf-8-sig")
    print("落盘: final_evaluation.json / final_val_probs.csv / final_oof_probs.csv", flush=True)
