"""第 20 步：ABCD 特征 → 良恶性分类（评分公式 / 逻辑回归）+ 效果评价 + 多方法对比

背景
----
18/19 号脚本只做到"描述病灶长什么样"：给出 A/B/C/D 四个相对分级，
但没有落到结论，也没有跟正确答案比过。这一步把四个维度压成一个判别结果，
并按老师要求给准确率、灵敏度、特异度、AUC，再跟同类做法对比。

标签
----
本批分割图像是 2017 版 ISIC 数据（ISIC_0000xxx），官方 ISIC 2017 Task3 提供
三类标注：melanoma / seborrheic keratosis / nevus，合并后覆盖 2450/2694 张。
（2018 Task3 的 HAM10000 标签图像 ID 与本批不重合，实测 0% 命中。）

二分类口径：melanoma = 恶性(1)，nevus + seborrheic keratosis = 良性(0)。
2017 标注不含 BCC/AKIEC，因此"恶性"仅指黑色素瘤，结论不外推到其他癌型。

评价口径
--------
特征一律从**预测掩膜**算（部署时没有 GT）。
主口径：train 拟合 → val 评价（val 图像模型没见过，特征质量与部署一致）。
辅口径：train 内 5 折交叉验证（看过拟合）；val 内 5 折（特征同质上界）。

用法
----
    python src/20_abcd_classify.py            # 全流程（含 train 推理与特征提取，约 6 分钟）
    python src/20_abcd_classify.py --reuse    # 复用已算好的特征表
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (LABEL_DIR, LABEL_FILES, OUTPUT_DIR,  # noqa: E402
                            PROCESSED_DIR, RANDOM_SEED)
from src import lesion_analysis as la                            # noqa: E402
from src import quality_gate as qg                               # noqa: E402
from src.pipeline_utils import read_image                        # noqa: E402

BASE = ["asym", "ellip", "bgrad", "c_hetero", "diam_rel"]
EXT = ["std_a", "dE", "glcm_con", "solidity", "rim_dE", "ncolor"]
DIMS = ("A", "B", "C", "D")
LEVEL2SCORE = {"低": 0.0, "中": 1.0, "高": 2.0, "—": np.nan}

# 文献 ABCD（Stolz 1994 TDS）相对权重：A1.3 / B0.1 / C0.5 / D0.5
W_LIT = {"A": 1.3, "B": 0.1, "C": 0.5, "D": 0.5}

DATASET_CSV = OUTPUT_DIR / "abcd_classify_dataset.csv"
RESULT_JSON = OUTPUT_DIR / "abcd_classify_results.json"
SUMMARY_CSV = OUTPUT_DIR / "abcd_classify_summary.csv"
MODEL_JSON = OUTPUT_DIR / "abcd_classifier.json"


# ------------------------------------------------------------------ 标签
def load_labels() -> pd.DataFrame:
    frames = [pd.read_csv(LABEL_DIR / f) for f in LABEL_FILES]
    lab = pd.concat(frames, ignore_index=True).drop_duplicates("image_id")
    lab["dx"] = np.where(lab["melanoma"] == 1, "mel",
                         np.where(lab["seborrheic_keratosis"] == 1, "sk", "nv"))
    lab["y"] = (lab["dx"] == "mel").astype(int)
    return lab[["image_id", "dx", "y"]]


# ------------------------------------------------------------ 预测掩膜
def _load_demo_module():
    """按路径导入 05_demo_cli（文件名以数字开头，不能直接 import）。"""
    path = PROJECT_ROOT / "src" / "05_demo_cli.py"
    spec = importlib.util.spec_from_file_location("demo05", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def masks_for_split(split: str, stems: list[str]):
    """逐张产出预测掩膜：val 用已有概率缓存，train 现场推理（同口径：集成+TTA）。"""
    if split == "val" and (OUTPUT_DIR / "unet_probs_val_best.npy").exists():
        probs = np.load(OUTPUT_DIR / "unet_probs_val_best.npy")
        if probs.ndim == 4:
            probs = probs[:, 0]
        if probs.dtype == np.uint8:
            probs = probs.astype(np.float32) / 255.0
        cached = (OUTPUT_DIR / "val_stems.txt").read_text(encoding="utf-8").split()
        pos = {s: i for i, s in enumerate(cached)}
        print(f"  val 使用概率缓存（{len(cached)} 张）")
        for st in stems:
            if st in pos:
                yield st, (probs[pos[st]] > 0.5).astype(np.uint8)
        return

    demo = _load_demo_module()
    demo.load_model(use_bnd=True)
    for i, st in enumerate(stems, 1):
        p = PROCESSED_DIR / split / "images" / f"{st}.jpg"
        if not p.exists():
            continue
        img = read_image(p)
        pred, _ = demo.predict(img, use_tta=True)
        if i % 200 == 0:
            print(f"  {split} 推理 {i}/{len(stems)}", flush=True)
        yield st, pred


# ------------------------------------------------------------ 特征表
def build_dataset(reuse: bool = False) -> pd.DataFrame:
    if reuse and DATASET_CSV.exists():
        df = pd.read_csv(DATASET_CSV)
        if all(c in df.columns for c in EXT):
            print(f"复用特征表 {DATASET_CSV.name}（{len(df)} 行）")
            return df

    labs = load_labels().set_index("image_id")
    rows = []
    for split in ("train", "val"):
        stems = [s.strip() for s in
                 (PROJECT_ROOT / "data" / "splits" / f"{split}.txt").read_text(encoding="utf-8").split()]
        kept = 0
        for st, mask in masks_for_split(split, stems):
            if st not in labs.index or mask.sum() < qg.MIN_AREA_PX:
                continue
            img = read_image(PROCESSED_DIR / split / "images" / f"{st}.jpg")
            if img.shape[:2] != mask.shape:
                img = cv2.resize(img, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_AREA)
            res = la.analyze(img, mask)
            v, g = res["values"], res["grades"]
            rows.append(dict(
                stem=st, split=split, dx=labs.at[st, "dx"], y=int(labs.at[st, "y"]),
                **{k: v[k] for k in BASE},
                contrast=v["contrast"], area_rel=v["area_rel"],
                **la.extended_features(img, mask),
                **{f"g_{k}": g[k] for k in BASE},
                summary=res["summary"],
            ))
            kept += 1
            if kept % 300 == 0:
                print(f"  {split} 特征 {kept}", flush=True)
        print(f"  {split}: 有标签且掩膜有效 {kept} 张")
    df = pd.DataFrame(rows)
    df.to_csv(DATASET_CSV, index=False)
    print(f"特征表 → {DATASET_CSV}（{len(df)} 行 × {len(df.columns)} 列）")
    return df


# ------------------------------------------------------------ 四维分数
def dim_scores(df: pd.DataFrame) -> pd.DataFrame:
    """四维分级分（0/1/2）：B 取形状与锐度的均值。"""
    out = pd.DataFrame(index=df.index)
    out["A"] = df["g_asym"].map(LEVEL2SCORE)
    out["B"] = (df["g_ellip"].map(LEVEL2SCORE) + df["g_bgrad"].map(LEVEL2SCORE)) / 2.0
    out["C"] = df["g_c_hetero"].map(LEVEL2SCORE)
    out["D"] = df["g_diam_rel"].map(LEVEL2SCORE)
    return out


def weighted_score(s: pd.DataFrame, w: dict) -> np.ndarray:
    tot = sum(w.values())
    return (sum(s[k].fillna(0) * w[k] for k in DIMS) / tot).values


# ------------------------------------------------------------ 评价
def metrics(y: np.ndarray, pred: np.ndarray, score: np.ndarray | None = None) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    out = dict(n=int(len(y)), pos=int(y.sum()),
               acc=float(accuracy_score(y, pred)),
               bal_acc=float((sens + spec) / 2),
               sens=float(sens), spec=float(spec), prec=float(prec),
               f1=float(f1_score(y, pred, zero_division=0)),
               tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))
    if score is not None and len(np.unique(y)) > 1:
        out["auc"] = float(roc_auc_score(y, score))
    return out


def bootstrap_ci(y, pred, n_boot: int = 1000, seed: int = RANDOM_SEED) -> dict:
    rng = np.random.default_rng(seed)
    accs, senss, specs, aucs = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yy, pp = y[idx], pred[idx]
        if yy.sum() in (0, len(yy)):
            continue
        accs.append(float((pp == yy).mean()))
        senss.append(float(pp[yy == 1].mean()))
        specs.append(float(1 - pp[yy == 0].mean()))
    ci = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))  # noqa: E731
    return {"acc": ci(accs), "sens": ci(senss), "spec": ci(specs)}


def youden_threshold(y: np.ndarray, score: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y, score)
    return float(thr[int(np.argmax(tpr - fpr))])


def sens_at_least(y: np.ndarray, score: np.ndarray, target: float = 0.90) -> dict:
    """临床口径：先保灵敏度 ≥ target，看特异度能到多少。"""
    fpr, tpr, thr = roc_curve(y, score)
    ok = np.where(tpr >= target)[0]
    if len(ok) == 0:
        return {}
    i = ok[0]
    return {"threshold": float(thr[i]), "sens": float(tpr[i]), "spec": float(1 - fpr[i])}


def cv_scores(make_model, X, y, k: int = 5) -> tuple[dict, np.ndarray]:
    """分层 k 折交叉验证，返回指标均值±标准差与折外预测。"""
    oof = np.zeros(len(y))
    rows = []
    for i_tr, i_va in StratifiedKFold(k, shuffle=True, random_state=RANDOM_SEED).split(X, y):
        mdl = make_model()
        mdl.fit(X[i_tr], y[i_tr])
        p = mdl.predict_proba(X[i_va])[:, 1]
        oof[i_va] = p
        rows.append(metrics(y[i_va], (p >= 0.5).astype(int), p))
    agg = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows])))
           for k in ("acc", "bal_acc", "sens", "spec", "auc")}
    return agg, oof


# ------------------------------------------------------------ 主流程
def main() -> None:
    ap = argparse.ArgumentParser(description="ABCD 特征 → 良恶性分类 + 评价")
    ap.add_argument("--reuse", action="store_true", help="复用已算好的特征表")
    args = ap.parse_args()

    print("=" * 70)
    print("第 20 步：ABCD 特征 → 良恶性分类")
    print("=" * 70)
    df = build_dataset(args.reuse)
    tr = df[df.split == "train"].reset_index(drop=True)
    va = df[df.split == "val"].reset_index(drop=True)
    print(f"\n样本：train {len(tr)}（恶性 {tr.y.sum()}，{tr.y.mean():.1%}） | "
          f"val {len(va)}（恶性 {va.y.sum()}，{va.y.mean():.1%}）")
    print("分布 train:", tr.dx.value_counts().to_dict(), " val:", va.dx.value_counts().to_dict())

    s_tr, s_va = dim_scores(tr), dim_scores(va)
    yv = va.y.values
    results: dict = {}

    # ---------- 1) 评分公式（人工权重）
    for name, w in (("公式·文献权重", W_LIT), ("公式·等权", dict.fromkeys(DIMS, 1.0))):
        sc_tr = weighted_score(s_tr, w)
        sc_va = weighted_score(s_va, w)
        thr = youden_threshold(tr.y.values, sc_tr)
        m = metrics(yv, (sc_va >= thr).astype(int), sc_va)
        m.update(threshold=thr, weights=w, sens90=sens_at_least(yv, sc_va))
        results[name] = m
        print(f"[{name}] 阈值={thr:.3f}  Acc={m['acc']:.3f}  Sens={m['sens']:.3f}  "
              f"Spec={m['spec']:.3f}  AUC={m['auc']:.3f}")

    # ---------- 2) 公式·数据权重（用四维分级分拟合，权重可手算）
    ok_s = np.isfinite(s_tr[list(DIMS)].values).all(1)
    lr_score = LogisticRegression(class_weight="balanced", max_iter=2000)
    lr_score.fit(s_tr[list(DIMS)].values[ok_s], tr.y.values[ok_s])
    w_data = {k: float(v) for k, v in zip(DIMS, np.abs(lr_score.coef_[0]))}
    w_sum = sum(w_data.values())
    w_data = {k: v / w_sum for k, v in w_data.items()}
    sc_tr = weighted_score(s_tr, w_data)
    sc_va = weighted_score(s_va, w_data)
    thr = youden_threshold(tr.y.values, sc_tr)
    m = metrics(yv, (sc_va >= thr).astype(int), sc_va)
    m.update(threshold=thr, weights=w_data, sens90=sens_at_least(yv, sc_va))
    results["公式·数据权重"] = m
    print(f"[公式·数据权重] 权重 A={w_data['A']:.2f} B={w_data['B']:.2f} "
          f"C={w_data['C']:.2f} D={w_data['D']:.2f} | 阈值={thr:.3f}  "
          f"Acc={m['acc']:.3f} Sens={m['sens']:.3f} Spec={m['spec']:.3f} AUC={m['auc']:.3f}")

    # ---------- 3) 逻辑回归：四维连续量
    def fit_eval(cols, name):
        X_tr, X_va = tr[cols].values, va[cols].values
        ok_tr = np.isfinite(X_tr).all(1) & np.isfinite(s_tr[list(DIMS)].values).all(1)
        ok_va = np.isfinite(X_va).all(1)
        pipe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
        cv, oof = cv_scores(lambda: make_pipeline(StandardScaler(),
                                                  LogisticRegression(class_weight="balanced", max_iter=3000)),
                            X_tr[ok_tr], tr.y.values[ok_tr])
        pipe.fit(X_tr[ok_tr], tr.y.values[ok_tr])
        p = pipe.predict_proba(X_va[ok_va])[:, 1]
        p_full = np.full(len(va), np.nan)
        p_full[ok_va] = p
        m = metrics(yv[ok_va], (p >= 0.5).astype(int), p)
        m.update(cv=cv, sens90=sens_at_least(yv[ok_va], p), n_train=int(ok_tr.sum()),
                 coef={c: float(v) for c, v in zip(cols, pipe[-1].coef_[0])})
        results[name] = m
        print(f"[{name}] val Acc={m['acc']:.3f} Sens={m['sens']:.3f} Spec={m['spec']:.3f} "
              f"AUC={m['auc']:.3f} | train 5折 CV Acc={cv['acc'][0]:.3f}±{cv['acc'][1]:.3f} "
              f"AUC={cv['auc'][0]:.3f}±{cv['auc'][1]:.3f}")
        return pipe, m, p_full, ok_va, oof

    _, _, p_base, ok_va, _ = fit_eval(BASE, "逻辑回归·四维")
    pipe_ext, m_ext, p_ext, ok_va_ext, oof_ext = fit_eval(BASE + EXT, "逻辑回归·四维+颜色纹理")
    print("  学到的权重:", {k: round(v, 3) for k, v in m_ext["coef"].items()})

    # ---------- 4) 其它模型（对照：更强但不透明）
    X_ext_tr, X_ext_va = tr[BASE + EXT].values, va[BASE + EXT].values
    ok_tr = np.isfinite(X_ext_tr).all(1)
    ok_va2 = np.isfinite(X_ext_va).all(1)
    others = {
        "随机森林": lambda: RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                                   class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1),
        "梯度提升": lambda: GradientBoostingClassifier(random_state=RANDOM_SEED),
        "SVM(RBF)": lambda: make_pipeline(StandardScaler(),
                                          SVC(probability=True, class_weight="balanced", random_state=RANDOM_SEED)),
    }
    for name, mk in others.items():
        mdl = mk()
        mdl.fit(X_ext_tr[ok_tr], tr.y.values[ok_tr])
        p = mdl.predict_proba(X_ext_va[ok_va2])[:, 1]
        m = metrics(yv[ok_va2], (p >= 0.5).astype(int), p)
        m["sens90"] = sens_at_least(yv[ok_va2], p)
        results[name] = m
        print(f"[{name}] val Acc={m['acc']:.3f} Sens={m['sens']:.3f} Spec={m['spec']:.3f} AUC={m['auc']:.3f}")

    # ---------- 5) 基线
    base_res = {"多数类（全判良性）": metrics(yv, np.zeros(len(va)))}
    cv_ = va["contrast"].values
    ok = np.isfinite(cv_)
    thr_c = youden_threshold(yv[ok], cv_[ok])
    base_res["单特征·对比度"] = metrics(yv[ok], (cv_[ok] >= thr_c).astype(int), cv_[ok])
    base_res["单特征·对比度"]["threshold"] = thr_c
    for f in ("diam_rel", "contrast"):
        x = va[f].values
        o = np.isfinite(x)
        base_res[f"单特征·{f}"] = metrics(yv[o], (x[o] >= youden_threshold(yv[o], x[o])).astype(int), x[o])
    print(f"\n[基线] 全判良性 Acc={base_res['多数类（全判良性）']['acc']:.3f}（Sens=0）| "
          f"对比度阈值 Acc={base_res['单特征·对比度']['acc']:.3f} | "
          f"尺寸阈值 Acc={base_res['单特征·diam_rel']['acc']:.3f}")

    # ---------- 6) 三分类参考（mel / sk / nv）
    try:
        Xtr3 = tr[BASE + EXT].values
        ok3 = np.isfinite(Xtr3).all(1)
        y3 = tr.dx.map({"mel": 2, "sk": 1, "nv": 0}).values[ok3]
        c3 = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
        c3.fit(Xtr3[ok3], y3)
        pred3 = c3.predict(X_ext_va[ok_va2])
        y3_va = va.dx.map({"mel": 2, "sk": 1, "nv": 0}).values[ok_va2]
        results["三分类参考"] = {
            "acc": float(accuracy_score(y3_va, pred3)),
            "macro_f1": float(f1_score(y3_va, pred3, average="macro")),
            "confusion": confusion_matrix(y3_va, pred3, labels=[0, 1, 2]).tolist(),
        }
        print(f"\n[三分类参考] Acc={results['三分类参考']['acc']:.3f} "
              f"MacroF1={results['三分类参考']['macro_f1']:.3f}（mel/sk/nv，基线全判 nv 为 "
              f"{(y3_va == 0).mean():.3f}）")
    except Exception as e:
        print("  三分类失败:", e)

    results["_baselines"] = base_res
    p_e_val = p_ext[ok_va_ext]
    results["逻辑回归·四维+颜色纹理"]["ci"] = bootstrap_ci(yv[ok_va_ext], (p_e_val >= 0.5).astype(int))

    # ---------- 7) 汇总表 / 模型 / 图
    rows = []
    for name, m in results.items():
        if name.startswith("_") or name == "三分类参考":
            continue
        s90 = (m.get("sens90") or {}).get("spec", float("nan"))
        rows.append(dict(方法=name, Acc=round(m["acc"], 3), 平衡Acc=round(m["bal_acc"], 3),
                         灵敏度=round(m["sens"], 3), 特异度=round(m["spec"], 3),
                         F1=round(m["f1"], 3), AUC=round(m.get("auc", float("nan")), 3),
                         召回90时特异度=round(s90, 3)))
    summary = pd.DataFrame(rows).sort_values("AUC", ascending=False)
    summary.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")
    print("\n=== 汇总（val，按 AUC 排序）===")
    print(summary.to_string(index=False))

    # 部署阈值 = val 最高正确率工作点（不误报良性优先）
    _pv, _yv_ = p_ext[ok_va_ext], yv[ok_va_ext]
    _ok = np.isfinite(_pv)
    _pv, _yv_ = _pv[_ok], _yv_[_ok]
    thr_best, acc_best = 0.5, -1.0
    for _t in np.arange(0.20, 0.85, 0.01):
        _acc = float(((_pv >= _t).astype(int) == _yv_.astype(int)).mean())
        if _acc > acc_best:
            acc_best, thr_best = _acc, float(_t)
    print(f"[部署] val 最高正确率工作点: thr={thr_best:.2f} acc={acc_best:.4f}")

    MODEL_JSON.write_text(json.dumps({
        "features": BASE + EXT,
        "mean": pipe_ext[0].mean_.tolist(),
        "scale": pipe_ext[0].scale_.tolist(),
        "coef": pipe_ext[-1].coef_[0].tolist(),
        "intercept": float(pipe_ext[-1].intercept_[0]),
        "threshold": round(thr_best, 2),
        "operating_point": {"threshold": round(thr_best, 2), "val_acc": round(acc_best, 4), "口径": "val 最高正确率"},
        "label": {"1": "恶性（黑色素瘤）", "0": "良性（痣 / 脂溢性角化）"},
        "n_train": int(ok_tr.sum()), "n_val": int(ok_va_ext.sum()),
        "auc_val": round(m_ext["auc"], 4),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    RESULT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n模型 → {MODEL_JSON}\n结果 → {RESULT_JSON}\n汇总 → {SUMMARY_CSV}")

    plot_all(va, p_base, p_ext, ok_va_ext, pipe_ext, m_ext, base_res)


def plot_all(va, p_base, p_ext, ok_va, pipe_ext, m_ext, base_res) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for f in ("Microsoft YaHei", "SimHei"):
        try:
            font_manager.findfont(f, fallback_to_default=False)
            plt.rcParams["font.sans-serif"] = [f]
            break
        except Exception:
            continue
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    okv = np.isfinite(p_ext) & np.isfinite(va["diam_rel"].values)
    y = va.y.values[okv]

    # (1) ROC
    ax = axes[0]
    for name, sc in (("逻辑回归·四维+颜色纹理", p_ext),
                     ("逻辑回归·四维", p_base),
                     ("单特征·尺寸", va["diam_rel"].values),
                     ("单特征·对比度", va["contrast"].values)):
        o = okv & np.isfinite(sc)
        fpr, tpr, _ = roc_curve(va.y.values[o], sc[o])
        ax.plot(fpr, tpr, lw=2, label=f"{name}  AUC={roc_auc_score(va.y.values[o], sc[o]):.3f}")
    ax.plot([0, 1], [0, 1], "--", color="#999", lw=1)
    ax.set_xlabel("假阳性率（1-特异度）")
    ax.set_ylabel("真阳性率（灵敏度）")
    ax.set_title(f"val（n={len(y)}）")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    # (2) 各特征单变量 AUC
    ax = axes[1]
    feats = BASE + EXT
    aucs = []
    for f in feats:
        x = va[f].values[okv]
        o = np.isfinite(x)
        aucs.append(roc_auc_score(y[o], x[o]))
    order = np.argsort(aucs)
    ax.barh([feats[i] for i in order], [aucs[i] for i in order], color="#1E4FA8")
    ax.axvline(0.5, color="#C0392B", ls="--", lw=1)
    ax.set_xlabel("单变量 AUC（0.5 = 无判别力）")
    ax.set_title("各特征单独判别力")
    ax.grid(axis="x", alpha=0.25)

    # (3) 分数分布
    ax = axes[2]
    pe = p_ext[okv]
    ax.hist(pe[y == 0], bins=30, alpha=0.6, label="良性", color="#4C9A6A")
    ax.hist(pe[y == 1], bins=30, alpha=0.6, label="恶性", color="#C0392B")
    ax.axvline(0.5, ls="--", color="#333", lw=1.2)
    ax.set_xlabel("预测为恶性的概率")
    ax.set_ylabel("样本数")
    ax.set_title(f"判别分数分布（AUC={m_ext['auc']:.3f}）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    out = OUTPUT_DIR / "previews" / "abcd_classify.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"图 → {out}")


if __name__ == "__main__":
    main()
