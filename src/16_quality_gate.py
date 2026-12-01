"""
第 16 步：特征量化的落地产出 —— 误差归因排序 + 无 GT 质量门控

此前 A/B/C 特征只做了描述统计（分布、互相相关性），没有回答"特征有什么用"。
本脚本把三个问题一次算清：

1. 归因排序：哪个量最能解释逐图 IoU？（GT 侧特征，用于解释"误差从哪来"）
2. 预测侧可行性：把 contrast / boundary_grad 从 GT 掩膜改到**预测掩膜**上算，
   推理时不需要 GT 也能得到 → 判断能否做成 Demo 的可信度预警。
3. 门控效果：低可信组的 IoU 掉多少、严重失败命中率多少（5 折 CV，AUC）。

口径说明：
- contrast      = |Lab-L(病灶内) − Lab-L(皮肤环)|，inner 腐蚀 7px，ring 膨胀 25−7px
- boundary_grad = 边界带（内 3 外 3）上的 Sobel 梯度均值
- 预测侧版本把上述 inner/ring/band 全部由预测掩膜（概率>0.5）给出

输出：
- outputs/quality_gate.csv          逐图：GT侧/预测侧特征 + IoU + 门控打分
- outputs/previews/feature_value.png 双面板图（归因排序 + 门控效果）
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import OUTPUT_DIR, PROCESSED_DIR, PREVIEW_DIR  # noqa: E402
from src.pipeline_utils import read_image  # noqa: E402

MAIN_THR = 0.5
K_IN, K_OUT = 7, 25          # 与 06_error_analysis.py 一致
BAD_IOU = 0.5


# ---------------------------------------------------------------- 特征计算
def image_features(img_rgb: np.ndarray, mask: np.ndarray) -> dict:
    """给定图像 + 任意掩膜（GT 或预测），返回 contrast / boundary_grad / area_rel。"""
    h, w = mask.shape
    m = (mask > 0).astype(np.uint8)
    if m.sum() < 30:
        return dict(contrast=np.nan, boundary_grad=np.nan, area_rel=float(m.mean()))

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_l = lab[:, :, 0] * (100.0 / 255.0)

    ki = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K_IN, K_IN))
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K_OUT, K_OUT))
    inner = cv2.erode(m, ki, iterations=1)
    outer = cv2.dilate(m, ko, iterations=1)
    ring = (outer > 0) & (cv2.dilate(m, ki, iterations=1) == 0)

    contrast = np.nan
    if inner.sum() >= 10 and ring.sum() >= 10:
        contrast = float(abs(lab_l[inner > 0].mean() - lab_l[ring].mean()))

    # 边界带梯度：掩膜边缘外扩/内缩 3px 之间
    b3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    band = (cv2.dilate(m, b3) > 0) & (cv2.erode(m, b3) == 0)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    boundary_grad = float(mag[band].mean()) if band.sum() > 0 else np.nan

    return dict(contrast=contrast, boundary_grad=boundary_grad, area_rel=float(m.mean()))


def build_pred_side() -> pd.DataFrame:
    """用集成+TTA 概率缓存 + 预测掩膜，重算一遍 contrast / boundary_grad。"""
    cache = OUTPUT_DIR / "quality_gate_pred_side.csv"
    if cache.exists():
        print("  预测侧特征命中缓存")
        return pd.read_csv(cache)

    prob_path = OUTPUT_DIR / "unet_probs_val_best.npy"
    stems_path = OUTPUT_DIR / "val_stems.txt"
    probs = np.load(prob_path)
    if probs.ndim == 4:
        probs = probs[:, 0]
    if probs.dtype == np.uint8:
        probs = probs.astype(np.float32) / 255.0
    stems = stems_path.read_text(encoding="utf-8").split()

    rows = []
    for i, stem in enumerate(stems):
        img_path = PROCESSED_DIR / "val" / "images" / f"{stem}.jpg"
        if not img_path.exists():
            continue
        img = read_image(img_path)
        if img.shape[:2] != probs.shape[1:]:
            img = cv2.resize(img, (probs.shape[2], probs.shape[1]), interpolation=cv2.INTER_AREA)
        pred = (probs[i] > MAIN_THR).astype(np.uint8)
        f = image_features(img, pred)
        rows.append(dict(stem=stem, **{f"pred_{k}": v for k, v in f.items()}))
        if (i + 1) % 100 == 0:
            print(f"  预测侧特征 {i + 1}/{len(stems)}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(cache, index=False, encoding="utf-8-sig")
    return out


# ---------------------------------------------------------------- 评估
def cv_report(X: np.ndarray, y: np.ndarray, tag: str) -> dict:
    kf = KFold(5, shuffle=True, random_state=42)
    out = {}
    for name, mdl in [("Ridge", make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))),
                      ("GBDT", GradientBoostingRegressor(n_estimators=200, max_depth=2,
                                                         learning_rate=0.05, random_state=42))]:
        pred = cross_val_predict(mdl, X, y, cv=5 and kf)
        out[name] = dict(r2=r2_score(y, pred), mae=float(np.abs(pred - y).mean()),
                         spearman=float(stats.spearmanr(pred, y).statistic), pred=pred)
    bad = (y < BAD_IOU).astype(int)
    out["auc"] = {k: float(roc_auc_score(bad, -out[k]["pred"])) for k in ("Ridge", "GBDT")}
    out["n_bad"] = int(bad.sum())
    best = max(("Ridge", "GBDT"), key=lambda k: out[k]["r2"])
    print(f"  [{tag}] 最佳={best}  R2={out[best]['r2']:+.3f}  MAE={out[best]['mae']:.4f}  "
          f"Spearman={out[best]['spearman']:.3f}  严重失败AUC={out['auc'][best]:.3f}")
    return out


def group_table(df: pd.DataFrame, key: str, nq: int = 5) -> pd.DataFrame:
    d = df.dropna(subset=[key, "iou"]).copy()
    d["q"] = pd.qcut(d[key], nq, labels=False, duplicates="drop")
    g = d.groupby("q").agg(n=("iou", "size"), iou_mean=("iou", "mean"),
                           iou_median=("iou", "median"),
                           bad=("iou", lambda s: int((s < BAD_IOU).sum())))
    g["bad_rate"] = g["bad"] / g["n"]
    return g


# ---------------------------------------------------------------- 作图
def make_figure(rho_tbl: pd.DataFrame, g_pred: pd.DataFrame, cv: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5), gridspec_kw={"width_ratios": [1.15, 1]})

    # 左：归因排序
    ax = axes[0]
    t = rho_tbl.sort_values("rho_abs")
    colors = ["#D9534F" if r > 0.3 else ("#E8A33D" if r > 0.15 else "#B9C2CF") for r in t["rho_abs"]]
    ax.barh(t["label"], t["rho_abs"], color=colors, height=0.66)
    for yi, (v, lab) in enumerate(zip(t["rho_abs"], t["label"])):
        ax.text(v + 0.012, yi, f"{v:.2f}", va="center", fontsize=10.5, color="#334155")
    ax.set_xlim(0, max(0.62, t["rho_abs"].max() * 1.18))
    ax.set_xlabel("与逐图 IoU 的 |Spearman ρ|", fontsize=11)
    ax.set_title("误差主因是光度，不是几何", fontsize=13, pad=9)
    ax.grid(axis="x", alpha=0.25, ls="--")
    ax.tick_params(labelsize=10.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # 右：预测侧 contrast 门控
    ax = axes[1]
    labels = [f"Q{i + 1}" for i in range(len(g_pred))]
    vals = g_pred["iou_mean"].values
    bars = ax.bar(labels, vals, color="#1E4FA8", width=0.6, alpha=0.88)
    bars[0].set_color("#D9534F")
    for b, v, r in zip(bars, vals, g_pred["bad_rate"].values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=10.5,
                color="#1A2230")
        if r > 0:
            ax.text(b.get_x() + b.get_width() / 2, v + 0.055, f"失败{int(round(r * 100))}%",
                    ha="center", fontsize=9, color="#D9534F")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("预测侧 contrast 五分位（低 → 高，无需 GT）", fontsize=11)
    ax.set_ylabel("组内平均 IoU", fontsize=11)
    ax.set_title(f"无 GT 门控：最低组 {vals[0]:.2f} → 最高组 {vals[-1]:.2f}", fontsize=13, pad=9)
    ax.grid(axis="y", alpha=0.25, ls="--")
    ax.tick_params(labelsize=10.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"图：{path}")


# ---------------------------------------------------------------- 主流程
def main() -> None:
    ab = pd.read_csv(OUTPUT_DIR / "feature_AB_val.csv").drop_duplicates("stem")
    cc = pd.read_csv(OUTPUT_DIR / "feature_C_val.csv").drop_duplicates("stem")[["stem", "c_hetero"]]
    mt = pd.read_csv(OUTPUT_DIR / "unet_metrics_val.csv")
    df = mt.merge(ab, on="stem", how="inner").merge(cc, on="stem", how="inner")
    print(f"GT 侧特征表：{df.shape[0]} 张")

    # 1) 归因排序
    feats = {
        "contrast": "亮度对比度（浅色病变）",
        "boundary_grad": "边界梯度（模糊程度）",
        "asym": "A 不对称（180°）",
        "compact": "B 圆度 P²/4πA",
        "area_rel": "病灶相对面积",
        "c_hetero": "C 颜色异质度",
        "solidity": "solidity 凸度",
        "hair_ratio": "毛发像素占比",
    }
    rows = []
    for k, lab in feats.items():
        if k not in df:
            continue
        v = df[k].replace([np.inf, -np.inf], np.nan)
        ok = v.notna() & df["iou"].notna()
        rho, p = stats.spearmanr(v[ok], df["iou"][ok])
        rows.append(dict(key=k, label=lab, rho=rho, rho_abs=abs(rho), p=p))
    rho_tbl = pd.DataFrame(rows)
    print("\n=== 归因排序（与 IoU 的 Spearman）===")
    for _, r in rho_tbl.sort_values("rho_abs", ascending=False).iterrows():
        print(f"  {r['label']:<20s} ρ={r['rho']:+.3f}  p={r['p']:.1e}")

    # 2) 预测侧特征
    print("\n计算预测侧特征（预测掩膜，无需 GT）...")
    pred_df = build_pred_side()
    df = df.merge(pred_df, on="stem", how="left")
    print(f"  预测侧覆盖 {df['pred_contrast'].notna().sum()}/{len(df)}")

    # 3) GT 侧 vs 预测侧对照
    ok = df["pred_contrast"].notna() & df["contrast"].notna()
    r_same = stats.spearmanr(df.loc[ok, "contrast"], df.loc[ok, "pred_contrast"])
    print(f"\nGT侧 vs 预测侧 contrast 一致性：ρ={r_same.statistic:.3f}")

    print("\n=== 5 折 CV：能否预测逐图 IoU ===")
    img_cols = ["pred_contrast", "pred_boundary_grad", "hair_ratio", "ink_ratio"]
    sub = df.dropna(subset=["iou"]).copy()
    for c in img_cols:
        sub[c] = pd.to_numeric(sub[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    sub[img_cols] = sub[img_cols].fillna(sub[img_cols].median())

    y = sub["iou"].values
    cv_pred = cv_report(sub[["pred_contrast"]].values, y, "仅预测侧 contrast")
    cv_full = cv_report(sub[img_cols].values, y, "预测侧 4 量")

    # 4) 分组表
    g_gt = group_table(df, "contrast")
    sub["q_pred"] = pd.qcut(sub["pred_contrast"], 5, labels=False)
    g_pred = sub.groupby("q_pred").agg(iou_mean=("iou", "mean"), iou_median=("iou", "median"),
                                       n=("iou", "size"),
                                       bad=("iou", lambda s: int((s < BAD_IOU).sum())))
    g_pred["bad_rate"] = g_pred["bad"] / g_pred["n"]
    print("\n=== 预测侧 contrast 五分位 ===")
    for k, r in g_pred.iterrows():
        print(f"  Q{int(k) + 1}  n={int(r['n']):3d}  IoU均值={r['iou_mean']:.4f}  "
              f"严重失败={int(r['bad'])} 张 ({r['bad_rate'] * 100:.0f}%)")

    # 5) 存盘
    keep = ["stem", "iou", "dice", "contrast", "boundary_grad", "pred_contrast",
            "pred_boundary_grad", "asym", "compact", "area_rel", "c_hetero", "hair_ratio"]
    out = sub[keep].copy()
    out["q_pred"] = sub["q_pred"].values
    out.to_csv(OUTPUT_DIR / "quality_gate.csv", index=False, encoding="utf-8-sig")

    make_figure(rho_tbl, g_pred, cv_full, PREVIEW_DIR / "feature_value.png")

    # 6) 小结
    lift = g_pred["iou_mean"].iloc[-1] - g_pred["iou_mean"].iloc[0]
    print(f"\n结论：预测侧 contrast 最低组 vs 最高组 IoU 差 {lift:+.4f}")
    print(f"      仅用图像量预测 IoU：R2={cv_full[max(('Ridge', 'GBDT'), key=lambda k: cv_full[k]['r2'])]['r2']:+.3f}，"
          f"严重失败 AUC={max(cv_full['auc'].values()):.3f}")


if __name__ == "__main__":
    main()
