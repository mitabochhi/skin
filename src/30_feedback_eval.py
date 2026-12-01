"""第 30 步：周报反馈（11.25）落实——统计严谨性与消融。

对应陆老师三条：
1) 划分口径：已在 data/splits/split.json 冻结（见 28 号脚本），本脚本全部用该口径；
2) AUC 显著性：配对 bootstrap（B=2000，seed=42）给主表模型 AUC 95% CI 与
   配对差值 CI（重点 0.753 vs 0.690）；
3) 基线公平性：SVM/GBDT 同样 balanced 拟合，阈值一律"在 train 上调 Youden、
   到 val 上只套用"，不再用 val 调阈值。

附加（下周建议第 3 条）：消融 两组——
  仅 ABCD   = BASE 5 维（A/B/C/D，D 即相对尺寸直径）；
  去尺寸    = BASE+EXT 11 维去掉 diam_rel（10 维）；
产物（outputs/feedback/）：
  main_table_ci.csv      主表 + 95% CI + 公平阈值口径
  paired_auc_tests.csv   配对 bootstrap AUC 差值
  confusion_matrix.csv   部署模型（thr=0.70）val 混淆矩阵
  ablation.csv           消融结果
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import OUTPUT_DIR, RANDOM_SEED  # noqa: E402

BASE = ["asym", "ellip", "bgrad", "c_hetero", "diam_rel"]
EXT = ["std_a", "dE", "glcm_con", "solidity", "rim_dE", "ncolor"]
DIMS = ["A", "B", "C", "D"]
W_LIT = {"A": 1.3, "B": 0.1, "C": 0.5, "D": 0.5}  # 与 20 号一致（公式·文献权重）
OUT = OUTPUT_DIR / "feedback"
OUT.mkdir(exist_ok=True)
B_BOOT = 2000


def load():
    df = pd.read_csv(OUTPUT_DIR / "abcd_classify_dataset.csv")
    tr = df[df.split == "train"].reset_index(drop=True)
    va = df[df.split == "val"].reset_index(drop=True)
    return tr, va


LEVEL2SCORE = {"低": 0.0, "中": 1.0, "高": 2.0, "—": np.nan}


def dim_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """与 20 号完全一致的四维分级分（0/1/2）：B 取形状与锐度均值。"""
    s = pd.DataFrame(index=frame.index)
    s["A"] = frame["g_asym"].map(LEVEL2SCORE)
    s["B"] = (frame["g_ellip"].map(LEVEL2SCORE) + frame["g_bgrad"].map(LEVEL2SCORE)) / 2.0
    s["C"] = frame["g_c_hetero"].map(LEVEL2SCORE)
    s["D"] = frame["g_diam_rel"].map(LEVEL2SCORE)
    return s


def balanced_sw(y):
    n, n1 = len(y), int(y.sum())
    w1 = n / (2 * n1) if n1 else 1.0
    w0 = n / (2 * (n - n1)) if n1 < n else 1.0
    return np.where(np.asarray(y) == 1, w1, w0)


def lr_pipe():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))


def fit_val_probs(tr, va, cols, name, sw=None):
    """train 拟合 → val 概率（NaN 行剔除，返回与 va 对齐的完整长度向量）。"""
    X_tr, X_va = tr[cols].values, va[cols].values
    ok_tr = np.isfinite(X_tr).all(1)
    ok_va = np.isfinite(X_va).all(1)
    mdl = lr_pipe()
    mdl.fit(X_tr[ok_tr], tr.y.values[ok_tr])
    p = np.full(len(va), np.nan)
    p[ok_va] = mdl.predict_proba(X_va[ok_va])[:, 1]
    print(f"  [{name}] train n={ok_tr.sum()} val n={ok_va.sum()}")
    return p, ok_va


def formula_data_weight_probs(tr, va):
    """复现 20 号"公式·数据权重"：四维分级分 + |LR| 归一权重。"""
    s_tr = dim_scores(tr)
    ok_s = np.isfinite(s_tr[DIMS].values).all(1)
    lr = LogisticRegression(class_weight="balanced", max_iter=2000)
    lr.fit(s_tr[DIMS].values[ok_s], tr.y.values[ok_s])
    w = np.abs(lr.coef_[0]);  w = w / w.sum()
    p_tr = np.full(len(tr), np.nan)
    p_tr[ok_s] = s_tr[DIMS].values[ok_s] @ w
    s_va = dim_scores(va)
    p_va = np.full(len(va), np.nan)
    ok = np.isfinite(s_va[DIMS].values).all(1)
    p_va[ok] = s_va[DIMS].values[ok] @ w
    print(f"  [公式·数据权重] 权重={dict(zip(DIMS, w.round(3)))} val n={ok.sum()}")
    return p_va, p_tr, ok


def youden_on_train(y_tr, sc_tr):
    ok = np.isfinite(sc_tr)
    fpr, tpr, thr = roc_curve(y_tr[ok], sc_tr[ok])
    return float(thr[int(np.argmax(tpr - fpr))])


def auc_ci(y, p, b=B_BOOT, seed=RANDOM_SEED):
    ok = np.isfinite(p)
    y, p = np.asarray(y)[ok], np.asarray(p)[ok]
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y)
    for _ in range(b):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.sum() in (0, len(yy)):
            continue
        aucs.append(roc_auc_score(yy, p[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(roc_auc_score(y, p)), float(lo), float(hi), int(len(y))


def paired_diff_ci(y, p1, p2, b=B_BOOT, seed=RANDOM_SEED):
    """配对 bootstrap：auc(p1)-auc(p2) 的 95% CI（同一样本同一索引）。"""
    ok = np.isfinite(p1) & np.isfinite(p2)
    y, p1, p2 = np.asarray(y)[ok], np.asarray(p1)[ok], np.asarray(p2)[ok]
    rng = np.random.default_rng(seed)
    diffs = []
    n = len(y)
    for _ in range(b):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.sum() in (0, len(yy)):
            continue
        diffs.append(roc_auc_score(yy, p1[idx]) - roc_auc_score(yy, p2[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(np.mean(diffs)), float(lo), float(hi), float(np.mean(np.array(diffs) >= 0))


def row(y_va, p_va, y_tr, sc_tr, name):
    """一行汇总：AUC±CI、0.5 口径、train-Youden 阈值口径、train-最高正确率口径。"""
    auc, lo, hi, n = auc_ci(y_va, p_va)
    thr_yd = youden_on_train(y_tr, sc_tr)
    ok = np.isfinite(p_va)
    out = dict(模型=name, val_n=n, AUC=round(auc, 4), CI95=f"[{lo:.4f}, {hi:.4f}]")
    for tag, thr in (("0.5", 0.5), (f"Youden@train({thr_yd:.3f})", thr_yd)):
        pred = (p_va[ok] >= thr).astype(int)
        yy = y_va[ok]
        tp = int(((pred == 1) & (yy == 1)).sum()); fp = int(((pred == 1) & (yy == 0)).sum())
        fn = int(((pred == 0) & (yy == 1)).sum()); tn = int(((pred == 0) & (yy == 0)).sum())
        out[f"Acc@{tag}"] = round((tp + tn) / len(yy), 4)
        out[f"Sens@{tag}"] = round(tp / max(tp + fn, 1), 4)
        out[f"Spec@{tag}"] = round(tn / max(tn + fp, 1), 4)
    return out


def formula_fixed_probs(tr, va, w):
    """固定权重公式（文献权重 / 等权）：四维分级分加权求和。"""
    s_tr, s_va = dim_scores(tr), dim_scores(va)
    def sc(s):
        p = np.full(len(s), np.nan)
        ok = np.isfinite(s[DIMS].values).all(1)
        p[ok] = s[DIMS].values[ok] @ np.array([w[k] for k in DIMS])
        return p, ok
    return (*sc(s_tr), *sc(s_va))


def main():
    print("=" * 70)
    print("第 30 步：反馈落实——bootstrap CI / 公平基线 / 消融 / 混淆矩阵")
    print("=" * 70)
    tr, va = load()
    y_tr, y_va = tr.y.values, va.y.values
    print(f"train {len(tr)}（恶性 {int(y_tr.sum())}） val {len(va)}（恶性 {int(y_va.sum())}）\n")

    # ---- 8 方法 + 2 消融，统一接口：每个模型给 val 概率与 train 概率（train 概率仅用于调阈值）
    def fit_lr_train_and_val(cols):
        X_tr, X_va = tr[cols].values, va[cols].values
        ok_tr = np.isfinite(X_tr).all(1); ok_va = np.isfinite(X_va).all(1)
        m = lr_pipe(); m.fit(X_tr[ok_tr], y_tr[ok_tr])
        p_tr = np.full(len(tr), np.nan); p_tr[ok_tr] = m.predict_proba(X_tr[ok_tr])[:, 1]
        p_va = np.full(len(va), np.nan); p_va[ok_va] = m.predict_proba(X_va[ok_va])[:, 1]
        print(f"  [LR·{len(cols)}维] train n={ok_tr.sum()} val n={ok_va.sum()}")
        return p_va, p_tr

    def fit_other(make_m, name, sw=False):
        X_tr, X_va = tr[BASE + EXT].values, va[BASE + EXT].values
        ok_tr = np.isfinite(X_tr).all(1); ok_va = np.isfinite(X_va).all(1)
        m = make_m()
        if sw:
            m.fit(X_tr[ok_tr], y_tr[ok_tr], sample_weight=balanced_sw(y_tr[ok_tr]))
        else:
            m.fit(X_tr[ok_tr], y_tr[ok_tr])
        p_tr = np.full(len(tr), np.nan); p_tr[ok_tr] = m.predict_proba(X_tr[ok_tr])[:, 1]
        p_va = np.full(len(va), np.nan); p_va[ok_va] = m.predict_proba(X_va[ok_va])[:, 1]
        print(f"  [{name}] train n={ok_tr.sum()} val n={ok_va.sum()}")
        return p_va, p_tr

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC

    pf_lit_tr, pf_lit_va_ok = None, None
    f_lit_tr, f_lit_ok, f_lit, _ = formula_fixed_probs(tr, va, W_LIT)
    f_eq_tr, f_eq_ok, f_eq, _ = formula_fixed_probs(tr, va, dict.fromkeys(DIMS, 1.0))
    f_dat_tr, f_dat_ok, f_dat, _ = None, None, None, None  # 占位，下行覆盖
    s_tr = dim_scores(tr); s_va = dim_scores(va)
    ok_s = np.isfinite(s_tr[DIMS].values).all(1)
    lr_w = LogisticRegression(class_weight="balanced", max_iter=2000)
    lr_w.fit(s_tr[DIMS].values[ok_s], y_tr[ok_s])
    w_dat = np.abs(lr_w.coef_[0]); w_dat = w_dat / w_dat.sum()
    f_dat_tr = np.full(len(tr), np.nan); f_dat_tr[ok_s] = s_tr[DIMS].values[ok_s] @ w_dat
    f_dat = np.full(len(va), np.nan)
    ok_dat = np.isfinite(s_va[DIMS].values).all(1)
    f_dat[ok_dat] = s_va[DIMS].values[ok_dat] @ w_dat
    print(f"  [公式·数据权重] 权重={dict(zip(DIMS, w_dat.round(3)))}")

    p_5, p5_tr = fit_lr_train_and_val(BASE)
    p_nosize, pns_tr = fit_lr_train_and_val([c for c in BASE + EXT if c != "diam_rel"])
    p_11, p11_tr = fit_lr_train_and_val(BASE + EXT)
    p_rf, prf_tr = fit_other(lambda: RandomForestClassifier(class_weight="balanced",
                                                            random_state=RANDOM_SEED), "随机森林·balanced")
    p_gb, pgb_tr = fit_other(lambda: GradientBoostingClassifier(random_state=RANDOM_SEED),
                             "GBDT·balanced权重", sw=True)
    p_svm, psvm_tr = fit_other(lambda: make_pipeline(StandardScaler(),
                                                     SVC(probability=True, class_weight="balanced",
                                                         random_state=RANDOM_SEED)), "SVM·balanced(RBF)")

    entries = [
        ("公式·文献权重", f_lit, f_lit_tr),
        ("公式·等权", f_eq, f_eq_tr),
        ("公式·数据权重", f_dat, f_dat_tr),
        ("逻辑回归·四维（ABCD 含尺寸）", p_5, p5_tr),
        ("逻辑回归·四维+颜色纹理（部署）", p_11, p11_tr),
        ("去尺寸（10 维，消融）", p_nosize, pns_tr),
        ("随机森林·balanced", p_rf, prf_tr),
        ("GBDT·balanced 权重", p_gb, pgb_tr),
        ("SVM·balanced（RBF）", p_svm, psvm_tr),
    ]

    # ---- 主表：AUC+CI、0.5 口径、train-Youden 口径
    rows = [row(y_va, p_va, y_tr, p_tr, name) for name, p_va, p_tr in entries]
    main_csv = pd.DataFrame(rows)
    main_csv.to_csv(OUT / "main_table_ci.csv", index=False, encoding="utf-8-sig")
    print("\n=== 主表（val，AUC 95% bootstrap CI，B=2000；阈值均 train 调 val 套用）===")
    print(main_csv.to_string(index=False))

    # ---- 配对差值（部署模型 vs 其余全部方法）
    drows = []
    pmap = {name: p_va for name, p_va, _ in entries}
    base_name = "逻辑回归·四维+颜色纹理（部署）"
    for name, p_va, _ in entries:
        if name == base_name:
            continue
        mean_d, lo, hi, frac = paired_diff_ci(y_va, pmap[base_name], p_va)
        drows.append(dict(对比=f"{base_name} vs {name}", AUC差=round(mean_d, 4),
                          CI95=f"[{lo:.4f}, {hi:.4f}]", bootstrap_显著率=round(float(frac), 4)))
    dcsv = pd.DataFrame(drows)
    dcsv.to_csv(OUT / "paired_auc_tests.csv", index=False, encoding="utf-8-sig")
    print("\n=== 配对 bootstrap AUC 差值（95% CI）===")
    print(dcsv.to_string(index=False))

    # ---- 混淆矩阵：主表每个模型，0.5 口径 + 各自 train-Youden 阈值口径
    cm_rows = []
    for name, p_va, p_tr in entries:
        thr_yd = youden_on_train(y_tr, p_tr)
        for tag, thr in (("0.5", 0.5), (f"youden@train({thr_yd:.3f})", thr_yd)):
            ok = np.isfinite(p_va)
            pred = (p_va[ok] >= thr).astype(int); yy = y_va[ok]
            tp = int(((pred == 1) & (yy == 1)).sum()); fp = int(((pred == 1) & (yy == 0)).sum())
            fn = int(((pred == 0) & (yy == 1)).sum()); tn = int(((pred == 0) & (yy == 0)).sum())
            cm_rows.append(dict(模型=name, 阈值口径=tag, threshold=round(float(thr), 4),
                                TP=tp, FP=fp, FN=fn, TN=tn,
                                Acc=round((tp + tn) / len(yy), 4),
                                Sens=round(tp / max(tp + fn, 1), 4),
                                Spec=round(tn / max(tn + fp, 1), 4)))
    cm = pd.DataFrame(cm_rows)
    cm.to_csv(OUT / "confusion_matrix_all.csv", index=False, encoding="utf-8-sig")
    print("\n=== 混淆矩阵（主表全模型 × 两种阈值口径）===")
    print(cm.to_string(index=False))

    # ---- 混淆矩阵：部署模型 thr=0.70（现行部署口径，单独留档）
    ok = np.isfinite(p_11)
    pred = (p_11[ok] >= 0.70).astype(int); yy = y_va[ok]
    tp = int(((pred == 1) & (yy == 1)).sum()); fp = int(((pred == 1) & (yy == 0)).sum())
    fn = int(((pred == 0) & (yy == 1)).sum()); tn = int(((pred == 0) & (yy == 0)).sum())
    pd.DataFrame([dict(threshold=0.70, TP=tp, FP=fp, FN=fn, TN=tn,
                       Acc=round((tp + tn) / len(yy), 4),
                       Sens=round(tp / max(tp + fn, 1), 4), Spec=round(tn / max(tn + fp, 1), 4))]
                 ).to_csv(OUT / "confusion_matrix.csv", index=False, encoding="utf-8-sig")

    # ---- 消融表
    abl = main_csv[main_csv.模型.str.contains("四维|去尺寸")][["模型", "val_n", "AUC", "CI95"]]
    abl.to_csv(OUT / "ablation.csv", index=False, encoding="utf-8-sig")
    print(f"\n产物 → {OUT}")
    print("（PH2 去尺寸归因：等 21 号特征落盘跑完后用 31 号脚本算）")


if __name__ == "__main__":
    main()
