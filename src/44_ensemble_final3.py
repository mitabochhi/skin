# -*- coding: utf-8 -*-
"""44_ensemble_final3.py — 最终集成 v3：八流细粒度权重搜索（复用已落盘概率，不重复推理）。

流：full18 + crop50 + crop384 + crop224L + full224L + lr（来自 oof/val_probs_final2.csv）
   + convnext + effnet（来自 42/43 号脚本落盘）。
权重与阈值只在 train OOF 上选，val 只评估一次。
输出 outputs/deep_classify/ensemble_final3.json + oof/val probs。
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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
    np.random.seed(RANDOM_SEED)
    tr_old = pd.read_csv(OUT / "oof_probs_final2.csv")
    va_old = pd.read_csv(OUT / "val_probs_final2.csv")

    names = ["full18", "crop50", "crop384", "crop224L", "full224L", "lr"]
    streams_tr = {k: tr_old[f"oof_{k}"].values.copy() for k in names}
    streams_va = {k: va_old[f"p_{k}"].values.copy() for k in names}

    for tag in ["convnext", "effnet", "crop224L_s2"]:
        if not ((OUT / f"oof_probs_{tag}.csv").exists() and (OUT / f"val_probs_{tag}.csv").exists()):
            print(f"  跳过缺失流 {tag}", flush=True)
            continue
        tr_new = pd.read_csv(OUT / f"oof_probs_{tag}.csv")
        va_new = pd.read_csv(OUT / f"val_probs_{tag}.csv")
        assert (tr_new.stem.values == tr_old.stem.values).all(), f"{tag} train stem 顺序不一致"
        assert (va_new.stem.values == va_old.stem.values).all(), f"{tag} val stem 顺序不一致"
        names.append(tag)
        streams_tr[tag] = tr_new["oof"].values.copy()
        streams_va[tag] = va_new["p_cnn"].values.copy()

    y_tr = tr_old.y.values.astype(int)
    y_va = va_old.y.values.astype(int)
    stems_tr, stems_va = tr_old.stem.values, va_old.stem.values
    print(f"train n={len(y_tr)} 恶性={int(y_tr.sum())} | val n={len(y_va)} 恶性={int(y_va.sum())}", flush=True)

    for k in names:
        print(f"  单流 {k}: val AUC={auc_fast(y_va, streams_va[k]):.4f}", flush=True)

    ztr = {k: z(v) for k, v in streams_tr.items()}
    zva = {k: z(v) for k, v in streams_va.items()}
    ok_tr_any = np.isfinite(ztr["lr"]) & np.isfinite(ztr["full18"])
    ok_va_any = np.isfinite(zva["lr"]) & np.isfinite(zva["full18"])

    grid = []
    for w in itertools.product([0, 0.1, 0.2, 0.3, 0.4, 0.5], repeat=len(names) - 1):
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
    print(f"\n最佳权重 {dict(zip(names, [round(x, 3) for x in w]))} thr={thr:.2f}")
    print(f"OOF acc={acc_oof:.4f} | val acc={acc:.4f} sens={sens:.3f} spec={spec:.3f} "
          f"AUC={a:.4f} CI [{lo:.3f},{hi:.3f}]")
    res = dict(best_weights=dict(zip(names, [round(x, 3) for x in w])), thr=float(thr),
               oof_acc=round(acc_oof, 4), val_acc=round(acc, 4), val_sens=round(sens, 4),
               val_spec=round(spec, 4), val_auc=round(a, 4),
               val_auc_ci=[round(lo, 4), round(hi, 4)])
    (OUT / "ensemble_final3.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    pd.DataFrame(dict(stem=stems_va, y=y_va, **{f"p_{k}": streams_va[k] for k in names},
                      p_best=pva)).to_csv(OUT / "val_probs_final3.csv", index=False,
                                          encoding="utf-8-sig")
    pd.DataFrame(dict(stem=stems_tr, y=y_tr, **{f"oof_{k}": streams_tr[k] for k in names})) \
        .to_csv(OUT / "oof_probs_final3.csv", index=False, encoding="utf-8-sig")
    print("落盘: ensemble_final3.json / val_probs_final3.csv / oof_probs_final3.csv", flush=True)
