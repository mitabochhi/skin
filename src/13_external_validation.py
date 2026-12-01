"""
本周任务②：特征 A 外部验证 —— PH2 专家不对称评分（0/1/2）能否被 A 区分

设计
----
- 专家评分来自 PH2 官方标注（expert_asym ∈ {0,1,2}，越大越不对称），随
  ph2_eval_metrics.csv 已带出；我们的 A 需要在 PH2 的 GT 掩膜上现算
  （直接复用 07 步的 asymmetry_180，掩膜按 08 步口径 >127 后最近邻缩到 256）。
- 外部验证要回答三个问题：
  ① 单调性：专家评分 0 < 1 < 2 时，A 的组中位数是否也单调递增；
  ② 相关性：A 与专家评分的 Spearman ρ（评分是序数，不用 Pearson 做主口径）；
  ③ 区分度：Kruskal-Wallis 三组检验 + 0 vs 2 的 Mann-Whitney U / AUC。
- 对照组：B（compactness，形状不规则度）同样过一遍——预期 A 与专家"不对称"
  评分的相关应明显高于 B，否则说明专家评的不是我们测的东西。

用法
----
    python src/13_external_validation.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import IMG_SIZE, OUTPUT_DIR  # noqa: E402
from src.pipeline_utils import read_mask  # noqa: E402

# 07 步脚本名以数字开头，不能用常规 import，按路径加载
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location(
    "feature_quant_07", PROJECT_ROOT / "src" / "07_feature_quant.py")
_fq = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_fq)
asymmetry_180 = _fq.asymmetry_180
border_features = _fq.border_features

from scipy import stats  # noqa: E402

PH2_ROOT = PROJECT_ROOT / "PH2Dataset" / "PH2 Dataset images"
PREVIEW_DIR = OUTPUT_DIR / "previews"


def load_ph2_mask(name: str) -> np.ndarray:
    p = PH2_ROOT / name / f"{name}_lesion" / f"{name}_lesion.bmp"
    m = read_mask(p)
    return cv2.resize(m, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)


def main():
    rows = []
    with open(OUTPUT_DIR / "ph2_eval_metrics.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    print(f"PH2 指标 {len(rows)} 例（含 expert_asym）")

    # ---- 补算 A / B ----
    recs = []
    for i, r in enumerate(rows, 1):
        if int(r["expert_asym"]) < 0:
            continue
        m = load_ph2_mask(r["name"])
        a_full, a_bbox = asymmetry_180(m)
        bf = border_features(m)
        recs.append(dict(name=r["name"], diag=r["diag"],
                         expert=int(r["expert_asym"]),
                         asym=a_full, asym_bbox=a_bbox,
                         compact=bf["compact"], solidity=bf["solidity"],
                         iou=float(r["iou"]), area_ratio=float(r["area_ratio"])))
        if i % 100 == 0:
            print(f"  {i}/{len(rows)}")

    out_csv = OUTPUT_DIR / "ph2_asym_external.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(recs)
    print(f"合并表 -> {out_csv}")

    A = np.array([r["asym"] for r in recs])
    AB = np.array([r["asym_bbox"] for r in recs])
    B = np.array([r["compact"] for r in recs])
    S = np.array([r["solidity"] for r in recs])
    E = np.array([r["expert"] for r in recs])

    # ---- ① 分组单调性 ----
    print("\n① 分组统计（专家评分 0/1/2）：")
    print(f"{'组':4s} {'n':>4s} {'A中位':>8s} {'A均值':>8s} {'A p25':>8s} {'A p75':>8s} "
          f"{'B中位':>8s} {'S中位':>8s}")
    group_stats = {}
    for g in (0, 1, 2):
        sel = E == g
        group_stats[g] = dict(
            n=int(sel.sum()),
            asym_median=round(float(np.median(A[sel])), 4),
            asym_mean=round(float(A[sel].mean()), 4),
            asym_p25=round(float(np.percentile(A[sel], 25)), 4),
            asym_p75=round(float(np.percentile(A[sel], 75)), 4),
            compact_median=round(float(np.median(B[sel])), 4),
            solidity_median=round(float(np.median(S[sel])), 4))
        gs = group_stats[g]
        print(f"{g:<4d} {gs['n']:4d} {gs['asym_median']:8.3f} {gs['asym_mean']:8.3f} "
              f"{gs['asym_p25']:8.3f} {gs['asym_p75']:8.3f} "
              f"{gs['compact_median']:8.3f} {gs['solidity_median']:8.3f}")
    med = [group_stats[g]["asym_median"] for g in (0, 1, 2)]
    monotonic = med[0] < med[1] < med[2]
    print(f"中位数单调递增（0<1<2）：{'是' if monotonic else '否'} -> {med}")

    # ---- ② 相关性（序数 → Spearman 为主）----
    ok = ~np.isnan(A)
    rho_a, p_a = stats.spearmanr(A[ok], E[ok])
    rho_b, p_b = stats.spearmanr(B[ok], E[ok])
    rho_s, p_s = stats.spearmanr(-S[ok], E[ok])          # solidity 越小越不对称，取负
    rho_ab, p_ab = stats.spearmanr(AB[ok], E[ok])
    print(f"\n② Spearman ρ（对专家评分）：")
    print(f"  A(180°旋转)      ρ={rho_a:.3f}  (p={p_a:.2e})")
    print(f"  A(外接框版)      ρ={rho_ab:.3f}  (p={p_ab:.2e})")
    print(f"  B(compactness)   ρ={rho_b:.3f}  (p={p_b:.2e})   <- 对照")
    print(f"  -solidity        ρ={rho_s:.3f}  (p={p_s:.2e})   <- 对照")

    # ---- ③ 组间检验与区分度 ----
    kw_a = stats.kruskal(*[A[E == g] for g in (0, 1, 2)])
    # AUC：P(A(2档) > A(0档))——评分越高 A 应越大
    u02 = stats.mannwhitneyu(A[E == 2], A[E == 0], alternative="greater")
    auc02 = u02.statistic / (np.sum(E == 0) * np.sum(E == 2))   # U/(n1*n2) = AUC
    kw_b = stats.kruskal(*[B[E == g] for g in (0, 1, 2)])
    print(f"\n③ Kruskal-Wallis：A χ²={kw_a.statistic:.1f} (p={kw_a.pvalue:.2e}) | "
          f"B χ²={kw_b.statistic:.1f} (p={kw_b.pvalue:.2e})")
    print(f"  A 区分 0档 vs 2档：Mann-Whitney AUC = {auc02:.3f}")

    # ---- 出图：A 按专家评分分组的箱线 + 散点 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    BLUE, DEEP, MID, RED = "#1E4FA8", "#0E3F8C", "#3D7BD9", "#D9534F"

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=200)
    ax = axes[0]
    data = [A[E == g] for g in (0, 1, 2)]
    bp = ax.boxplot(data, tick_labels=[f"0档(n={len(data[0])})",
                                       f"1档(n={len(data[1])})",
                                       f"2档(n={len(data[2])})"],
                    patch_artist=True, widths=0.55,
                    medianprops=dict(color=RED, lw=1.8))
    for box in bp["boxes"]:
        box.set(facecolor="#E8EFF8", edgecolor=BLUE, lw=1.2)
    rng = np.random.default_rng(42)
    for g, d in enumerate(data):
        ax.scatter(rng.normal(g + 1, 0.06, d.size), d, s=8, color=MID,
                   alpha=0.45, edgecolors="none", zorder=3)
    ax.set_xlabel("PH2 专家不对称评分", fontsize=10.5)
    ax.set_ylabel("特征 A（180° 旋转重叠度损失）", fontsize=10.5)
    ax.set_title(f"A 按专家评分分组（Spearman ρ={rho_a:.2f}）", fontsize=12, color=DEEP)

    ax = axes[1]
    jitter = rng.normal(0, 0.06, E.size)
    ax.scatter(E + jitter, A, s=12, color=BLUE, alpha=0.5, edgecolors="none")
    k, b = np.polyfit(E[ok], A[ok], 1)
    xs = np.linspace(-0.2, 2.2, 30)
    ax.plot(xs, k * xs + b, color=RED, lw=1.8, ls="--")
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("PH2 专家不对称评分", fontsize=10.5)
    ax.set_ylabel("特征 A", fontsize=10.5)
    ax.set_title(f"A vs 专家评分 散点（AUC(0 vs 2)={auc02:.2f}）", fontsize=12, color=DEEP)

    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.grid(alpha=0.2, ls=":")
    fig.tight_layout()
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PREVIEW_DIR / "ph2_asym_validation.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n图 -> {PREVIEW_DIR / 'ph2_asym_validation.png'}")

    summary = dict(n=len(recs), group_stats=group_stats, monotonic=bool(monotonic),
                   spearman_A=round(float(rho_a), 4), spearman_A_p=float(p_a),
                   spearman_Abbox=round(float(rho_ab), 4),
                   spearman_B=round(float(rho_b), 4),
                   spearman_negSolidity=round(float(rho_s), 4),
                   kruskal_A_chi2=round(float(kw_a.statistic), 2),
                   kruskal_A_p=float(kw_a.pvalue),
                   auc_0vs2=round(float(auc02), 4),
                   note="专家评分来自 PH2 官方标注；A 复用 07 步口径，掩膜按 08 步 256 口径")
    with open(OUTPUT_DIR / "ph2_external_validation.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"汇总 -> {OUTPUT_DIR / 'ph2_external_validation.json'}")


if __name__ == "__main__":
    main()
