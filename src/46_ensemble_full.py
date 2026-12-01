# -*- coding: utf-8 -*-
"""46_ensemble_full.py — 最终集成：覆盖全部流的权重搜索（向量化，修正末流权重恒 0 的问题）。

权重与阈值只在 train OOF 上选，val 只评估一次。
自动加载所有已落盘的 oof/val probs（final2 六流 + convnext + effnet + crop224L_s2）。
输出 outputs/deep_classify/ensemble_full.json + oof/val probs。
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


def best_oof_acc_and_thr(P, y, ok, thrs):
    """P: (n, m) 每列的 OOF 预测；返回每列最高 OOF acc 和对应阈值。"""
    best_acc = np.zeros(P.shape[1]); best_thr = np.zeros(P.shape[1])
    yy = y[ok].astype(np.int8)
    for t in thrs:
        acc = (P[ok] >= t).astype(np.int8).__eq__(yy[:, None]).mean(axis=0)
        better = acc > best_acc
        best_acc[better] = acc[better]; best_thr[better] = t
    return best_acc, best_thr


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

    Ztr = np.column_stack([z(streams_tr[k]) for k in names])
    Zva = np.column_stack([z(streams_va[k]) for k in names])
    ok_tr = np.isfinite(Ztr).all(axis=1)
    ok_va = np.isfinite(Zva).all(axis=1)
    print(f"OOF 特征齐全 {ok_tr.sum()}/{len(y_tr)} | val 特征齐全 {ok_va.sum()}/{len(y_va)}", flush=True)

    # 权重网格：以 0.1 为步长，所有流权重之和 = 1（最后一个流不再恒 0）
    n = len(names)
    grid = []
    for w in itertools.product(range(11), repeat=n - 1):
        s = sum(w)
        if s <= 10:
            grid.append(list(w) + [10 - s])
    W = np.array(grid, dtype=np.float32) / 10.0
    print(f"权重组合 {len(W)} 个 ...", flush=True)

    thrs = np.arange(0.30, 0.81, 0.01)
    best_acc = np.zeros(len(W)); best_thr = np.zeros(len(W))
    chunk = 256
    for i in range(0, len(W), chunk):
        P = Ztr[ok_tr] @ W[i:i + chunk].T
        a, t = best_oof_acc_and_thr(P, y_tr[ok_tr], np.ones(len(P), dtype=bool), thrs)
        best_acc[i:i + chunk] = a; best_thr[i:i + chunk] = t
    order = np.argsort(-best_acc)
    print(f"OOF 最高 acc={best_acc[order[0]]:.4f} (thr={best_thr[order[0]]:.2f})", flush=True)

    TOP = 20
    top_idx = order[:TOP]
    w_top = W[top_idx].mean(axis=0)
    thr = float(np.median(best_thr[top_idx]))
    ptr_top = Ztr[ok_tr] @ w_top
    rows = [(float(t), float((((ptr_top >= t).astype(int)) == y_tr[ok_tr]).mean())) for t in thrs]
    thr, acc_oof = max(rows, key=lambda r: r[1])

    pva = Zva @ w_top
    a = auc_fast(y_va, pva)
    lo, hi = boot_ci(y_va, pva)
    pred = (pva[ok_va] >= thr).astype(int)
    acc = float((pred == y_va[ok_va]).mean())
    sens = float(pred[y_va[ok_va] == 1].mean())
    spec = float((pred[y_va[ok_va] == 0] == 0).mean())
    print(f"\n最佳平均权重 {dict(zip(names, [round(float(x), 3) for x in w_top]))} thr={thr:.2f}")
    print(f"OOF acc={acc_oof:.4f} | val acc={acc:.4f} sens={sens:.3f} spec={spec:.3f} "
          f"AUC={a:.4f} CI [{lo:.3f},{hi:.3f}]")
    res = dict(best_weights=dict(zip(names, [round(float(x), 3) for x in w_top])), thr=float(thr),
               oof_acc=round(acc_oof, 4), val_acc=round(acc, 4), val_sens=round(sens, 4),
               val_spec=round(spec, 4), val_auc=round(a, 4),
               val_auc_ci=[round(lo, 4), round(hi, 4)],
               n_streams=len(names), streams=names, top=TOP)
    (OUT / "ensemble_full.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    pd.DataFrame(dict(stem=stems_va, y=y_va, **{f"p_{k}": streams_va[k] for k in names},
                      p_best=pva)).to_csv(OUT / "val_probs_full.csv", index=False,
                                          encoding="utf-8-sig")
    pd.DataFrame(dict(stem=stems_tr, y=y_tr, **{f"oof_{k}": streams_tr[k] for k in names})) \
        .to_csv(OUT / "oof_probs_full.csv", index=False, encoding="utf-8-sig")
    print("落盘: ensemble_full.json / val_probs_full.csv / oof_probs_full.csv", flush=True)
