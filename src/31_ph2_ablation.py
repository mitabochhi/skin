"""第 31 步：PH2 归因消融——0.878 是不是尺寸撑起来的（反馈落实项 3）。

口径：ISIC train 拟合的三种特征组合 → 同一套 PH2 200 张特征（21 号已落盘）
直接套用（零微调），比 AUC：
  全 11 维（现行） / 去尺寸 10 维（去掉 diam_rel） / 仅 ABCD 5 维。
配对 bootstrap 2000 次（seed=42）给差值 CI。
产物：outputs/feedback/ph2_ablation.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import OUTPUT_DIR, RANDOM_SEED  # noqa: E402

BASE = ["asym", "ellip", "bgrad", "c_hetero", "diam_rel"]
EXT = ["std_a", "dE", "glcm_con", "solidity", "rim_dE", "ncolor"]
OUT = OUTPUT_DIR / "feedback"


def lr_pipe():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))


def auc_pair_ci(y, p1, p2, b=2000, seed=RANDOM_SEED):
    ok = np.isfinite(p1) & np.isfinite(p2)
    y, p1, p2 = np.asarray(y)[ok], np.asarray(p1)[ok], np.asarray(p2)[ok]
    rng = np.random.default_rng(seed)
    d1, d2, diffs = [], [], []
    n = len(y)
    for _ in range(b):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.sum() in (0, len(yy)):
            continue
        d1.append(roc_auc_score(yy, p1[idx]))
        d2.append(roc_auc_score(yy, p2[idx]))
        diffs.append(d1[-1] - d2[-1])
    return (float(np.mean(d1)), float(np.percentile(d1, 2.5)), float(np.percentile(d1, 97.5)),
            float(np.mean(d2)), float(np.percentile(d2, 2.5)), float(np.percentile(d2, 97.5)),
            float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)),
            n)


def main():
    df_isic = pd.read_csv(OUTPUT_DIR / "abcd_classify_dataset.csv")
    tr = df_isic[df_isic.split == "train"]
    ph = pd.read_csv(OUTPUT_DIR / "ph2_classify.csv")
    print(f"ISIC train {len(tr)} | PH2 {len(ph)}（恶性 {int(ph.y.sum())}）")

    y_tr = tr.y.values
    variants = {
        "全11维（现行）": BASE + EXT,
        "去尺寸10维": [c for c in BASE + EXT if c != "diam_rel"],
        "仅ABCD 5维": BASE,
    }
    probs = {}
    for name, cols in variants.items():
        X_tr = tr[cols].values
        ok = np.isfinite(X_tr).all(1)
        m = lr_pipe()
        m.fit(X_tr[ok], y_tr[ok])
        X_ph = ph[cols].values
        ok_ph = np.isfinite(X_ph).all(1)
        p = np.full(len(ph), np.nan)
        p[ok_ph] = m.predict_proba(X_ph[ok_ph])[:, 1]
        probs[name] = p
        auc = roc_auc_score(ph.y.values[ok_ph], p[ok_ph])
        print(f"  [{name}] PH2 AUC={auc:.4f} (n={ok_ph.sum()})")

    y = ph.y.values
    rows = []
    for name, p in probs.items():
        a1, lo1, hi1, _, _, _, _, _, _, n = auc_pair_ci(y, p, p)
        rows.append(dict(特征组=name, PH2_n=n, AUC=round(a1, 4), CI95=f"[{lo1:.4f}, {hi1:.4f}]"))
    abl = pd.DataFrame(rows)

    drows = []
    for name in ("去尺寸10维", "仅ABCD 5维"):
        _, _, _, _, _, _, md, lod, hid, _ = auc_pair_ci(y, probs["全11维（现行）"], probs[name])
        drows.append(dict(对比=f"全11维 vs {name}", AUC差=round(md, 4), CI95=f"[{lod:.4f}, {hid:.4f}]"))
    pdiff = pd.DataFrame(drows)

    abl.to_csv(OUT / "ph2_ablation.csv", index=False, encoding="utf-8-sig")
    pdiff.to_csv(OUT / "ph2_ablation_paired.csv", index=False, encoding="utf-8-sig")
    print("\n=== PH2 消融（ISIC train 拟合，PH2 200 张直接套用）===")
    print(abl.to_string(index=False))
    print("\n=== PH2 配对差值 ===")
    print(pdiff.to_string(index=False))
    print(f"\n产物 → {OUT}")


if __name__ == "__main__":
    main()
