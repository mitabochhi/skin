"""
第 7 步（本周任务② 第一档）：病灶形态特征量化 —— 只做 A（不对称性）和 B（边界不规则度）

为什么先只做 A/B
----------------
A、B 都只用掩膜的几何信息，不依赖颜色校准；C（颜色）要先解决设备白平衡差异，
D（真实直径）要跑 ISIC 元数据 API，这两个留到下一步。

口径（重要，先说清楚再算）
------------------------
A 不对称性
    M 绕自身质心旋转 180°（等价于同时左右 + 上下翻转，整数像素运算、无插值误差）
    A = 1 - |M ∩ R(M)| / |M ∪ R(M)|      → 0 = 完全中心对称，越大越不对称
    说明：文献里 ABCD 的 A 常按 PCA 主轴对齐后做镜像差；这里用 180° 旋转是更简单、
    可复现的等价思路，少了主轴方向不稳定的问题（细长病灶主轴易被毛刺带偏）。

B 边界不规则度
    compactness = P² / (4πA)              → 1 = 圆，越大越不规则（主指标）
    solidity    = A / A_hull              → 1 = 凸，越小凹陷越多
    P 用 CHAIN_APPROX_NONE 在 256×256 上算，小面积的周长会被像素台阶高估，
    所以同时输出 area 与等效直径，便于检查 B 是否被面积带偏。

面积与规模（辅助量，不是 ABCD 的 D）
    area_px、equiv_diam_px = 2√(A/π)、area_rel = A / 256²、n_components（多发病灶）

用法
----
    python src/07_feature_quant.py              # 全量 val 519 张
    python src/07_feature_quant.py --split train --limit 200
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import IMG_SIZE, OUTPUT_DIR, PROCESSED_DIR, SPLIT_DIR  # noqa: E402

PREVIEW_DIR = OUTPUT_DIR / "previews"
MIN_AREA_PX = 30          # 小于这个面积（≈0.05% 图像）形状指标不可靠，记为 NaN


# ============================================================
# A：不对称性
# ============================================================
def asymmetry_180(mask01: np.ndarray) -> tuple[float, float]:
    """
    绕质心旋转 180° 后的重叠度损失。
    返回 (A_180, A_bbox)，A_bbox 为病灶外接框内 180° 旋转的版本（对细长病灶更稳）。
    """
    m = (mask01 > 0).astype(np.uint8)
    area = int(m.sum())
    if area < MIN_AREA_PX:
        return float("nan"), float("nan")

    ys, xs = np.nonzero(m)
    cy, cx = ys.mean(), xs.mean()
    h, w = m.shape
    # 绕 (cx,cy) 转 180°：p' = 2c - p，纯整数翻转、无插值
    rot = cv2.warpAffine(m, np.float32([[-1, 0, 2 * cx], [0, -1, 2 * cy]]),
                         (w, h), flags=cv2.INTER_NEAREST)
    inter = np.logical_and(m, rot).sum()
    union = np.logical_or(m, rot).sum()
    a_full = 1.0 - inter / union if union > 0 else float("nan")

    # 只在外接框内比较（去掉旋转后被裁掉的边角影响）
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    mc, rc = m[y0:y1, x0:x1], rot[y0:y1, x0:x1]
    inter = np.logical_and(mc, rc).sum()
    union = np.logical_or(mc, rc).sum()
    a_bbox = 1.0 - inter / union if union > 0 else float("nan")
    return float(a_full), float(a_bbox)


# ============================================================
# B：边界不规则度
# ============================================================
def border_features(mask01: np.ndarray) -> dict:
    """周长/面积/凸包 → compactness、solidity。多发病灶只取最大连通域算形状。"""
    m = (mask01 > 0).astype(np.uint8)
    if int(m.sum()) < MIN_AREA_PX:
        return dict(compact=np.nan, solidity=np.nan, n_comp=0)

    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    n_comp = max(n_comp - 1, 0)
    if n_comp == 0:
        return dict(compact=np.nan, solidity=np.nan, n_comp=0)

    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp_mask = (labels == largest).astype(np.uint8)

    cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    a = cv2.contourArea(c)
    p = cv2.arcLength(c, closed=True)
    a_hull = cv2.contourArea(cv2.convexHull(c))
    if a <= 0 or p <= 0:
        return dict(compact=np.nan, solidity=np.nan, n_comp=n_comp)

    return dict(compact=float(p ** 2 / (4 * np.pi * a)),
                solidity=float(a / a_hull) if a_hull > 0 else float("nan"),
                n_comp=int(n_comp))


# ============================================================
# 规模
# ============================================================
def size_features(mask01: np.ndarray) -> dict:
    a = float((mask01 > 0).sum())
    return dict(area_px=a,
                area_rel=a / (IMG_SIZE * IMG_SIZE),
                equiv_diam_px=float(2 * np.sqrt(a / np.pi)) if a > 0 else 0.0)


# ============================================================
# 统计与出图
# ============================================================
def describe(v: np.ndarray) -> dict:
    v = v[~np.isnan(v)]
    if v.size == 0:
        return {}
    return {"n": int(v.size), "mean": round(float(v.mean()), 4),
            "std": round(float(v.std()), 4),
            "p10": round(float(np.percentile(v, 10)), 4),
            "p25": round(float(np.percentile(v, 25)), 4),
            "median": round(float(np.percentile(v, 50)), 4),
            "p75": round(float(np.percentile(v, 75)), 4),
            "p90": round(float(np.percentile(v, 90)), 4),
            "max": round(float(v.max()), 4)}


def plot_dist(rows, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    BLUE, DEEP, MID, RED, GREY = "#1E4FA8", "#0E3F8C", "#3D7BD9", "#D9534F", "#8B97A8"
    A = np.array([r["asym"] for r in rows], dtype=np.float32)
    B = np.array([r["compact"] for r in rows], dtype=np.float32)
    area = np.array([r["area_px"] for r in rows], dtype=np.float32)
    ok = ~np.isnan(A) & ~np.isnan(B)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), dpi=200)

    # 1) A 分布
    ax = axes[0, 0]
    ax.hist(A[ok], bins=32, color=BLUE, alpha=0.85, edgecolor="white")
    med = np.median(A[ok])
    ax.axvline(med, color=RED, ls="--", lw=1.6)
    ax.text(med, ax.get_ylim()[1] * 0.92, f" 中位数 {med:.3f}", color=RED, fontsize=10)
    ax.set_xlabel("A 不对称性（180° 旋转重叠度损失）", fontsize=10.5)
    ax.set_ylabel("样本数", fontsize=10.5)
    ax.set_title(f"A 不对称性分布（n={int(ok.sum())}）", fontsize=12, color=DEEP)

    # 2) B 分布（x 轴截到 p99，长尾只 9 张 >6，截断后主分布才看得清）
    ax = axes[0, 1]
    b_ok = B[ok]
    x_cap = float(np.percentile(b_ok, 99))
    ax.hist(b_ok[b_ok <= x_cap], bins=40, color=MID, alpha=0.85, edgecolor="white")
    med_b = np.median(b_ok)
    ax.axvline(1.0, color=GREY, ls=":", lw=1.4)
    ax.axvline(med_b, color=RED, ls="--", lw=1.6)
    ax.text(med_b + x_cap * 0.015, ax.get_ylim()[1] * 0.86,
            f"中位数 {med_b:.2f}", color=RED, fontsize=10)
    ax.set_xlim(0.8, x_cap * 1.03)
    ax.set_xlabel("B 边界不规则度（P²/4πA，虚线=圆形基准 1.0）", fontsize=10.5)
    ax.set_ylabel("样本数", fontsize=10.5)
    ax.set_title(f"B 边界不规则度分布（n={int(ok.sum())}，x 轴截到 p99={x_cap:.1f}）",
                 fontsize=12, color=DEEP)

    # 3) A-B 相关性：两者是否在量同一件事
    ax = axes[1, 0]
    ax.scatter(A[ok], B[ok], s=9, color=BLUE, alpha=0.45, edgecolors="none")
    if ok.sum() > 10:
        r = float(np.corrcoef(A[ok], B[ok])[0, 1])
        k, b = np.polyfit(A[ok], B[ok], 1)
        xs = np.linspace(A[ok].min(), A[ok].max(), 50)
        ax.plot(xs, k * xs + b, color=RED, lw=1.8)
        ax.text(0.04, 0.92, f"Pearson r = {r:.2f}", transform=ax.transAxes,
                fontsize=10.5, color=DEEP)
    ax.set_xlabel("A 不对称性", fontsize=10.5)
    ax.set_ylabel("B 边界不规则度", fontsize=10.5)
    ax.set_title("A 与 B 的相关性（越相关说明测的越像同一件事）", fontsize=12, color=DEEP)

    # 4) B 是否被病灶面积带偏
    ax = axes[1, 1]
    ax.scatter(area[ok], B[ok], s=9, color=MID, alpha=0.45, edgecolors="none")
    if ok.sum() > 10:
        la = np.log10(np.clip(area[ok], 1, None))
        r2 = float(np.corrcoef(la, B[ok])[0, 1])
        ax.set_xscale("log")
        ax.text(0.04, 0.92, f"与 log(面积) 的 r = {r2:.2f}", transform=ax.transAxes,
                fontsize=10.5, color=DEEP)
    ax.set_xlabel("病灶面积（像素，对数轴）", fontsize=10.5)
    ax.set_ylabel("B 边界不规则度", fontsize=10.5)
    ax.set_title("B 的面积依赖性（像素台阶会导致小病灶周长高估）", fontsize=12, color=DEEP)

    for a in axes.ravel():
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.grid(alpha=0.2, ls=":")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"分布图 -> {out_path}")


# ============================================================
# 主流程
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张（调试用）")
    args = ap.parse_args()

    stems = [ln.strip() for ln in (SPLIT_DIR / f"{args.split}.txt")
             .read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit:
        stems = stems[: args.limit]
    mask_dir = PROCESSED_DIR / args.split / "masks"

    print("=" * 70)
    print(f"A/B 形态特征量化 | split={args.split} n={len(stems)} | 尺寸 {IMG_SIZE}×{IMG_SIZE}")
    print("=" * 70)

    rows = []
    for i, stem in enumerate(stems, 1):
        m = cv2.imread(str(mask_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        if m is None:
            print(f"  [跳过] 掩膜缺失 {stem}")
            continue
        mask01 = (m > 127).astype(np.uint8)
        a_full, a_bbox = asymmetry_180(mask01)
        bf = border_features(mask01)
        sf = size_features(mask01)
        rows.append(dict(stem=stem, asym=a_full, asym_bbox=a_bbox,
                         compact=bf["compact"], solidity=bf["solidity"],
                         n_comp=bf["n_comp"], **sf))
        if i % 150 == 0:
            print(f"  {i}/{len(stems)}")

    # ---- 逐样本表 ----
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / f"feature_AB_{args.split}.csv"
    fields = ["stem", "asym", "asym_bbox", "compact", "solidity", "n_comp",
              "area_px", "area_rel", "equiv_diam_px"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in fields})
    print(f"\n逐样本特征 -> {csv_path}")

    # ---- 描述统计 ----
    A = np.array([r["asym"] for r in rows], dtype=np.float32)
    A_b = np.array([r["asym_bbox"] for r in rows], dtype=np.float32)
    B = np.array([r["compact"] for r in rows], dtype=np.float32)
    S = np.array([r["solidity"] for r in rows], dtype=np.float32)
    area = np.array([r["area_px"] for r in rows], dtype=np.float32)
    diam = np.array([r["equiv_diam_px"] for r in rows], dtype=np.float32)
    n_comp = np.array([r["n_comp"] for r in rows], dtype=np.int32)

    stats = {
        "asym": describe(A),
        "asym_bbox": describe(A_b),
        "compact": describe(B),
        "solidity": describe(S),
        "area_px": describe(area),
        "equiv_diam_px": describe(diam),
        "n_comp_ge2_pct": round(float(np.mean(n_comp >= 2) * 100), 1),
    }
    print("\n描述统计：")
    print(f"{'特征':14s} {'n':>4s} {'mean':>7s} {'median':>7s} {'p10':>7s} {'p90':>7s} {'max':>8s}")
    for k in ["asym", "asym_bbox", "compact", "solidity", "area_px", "equiv_diam_px"]:
        d = stats[k]
        print(f"{k:14s} {d['n']:4d} {d['mean']:7.3f} {d['median']:7.3f} "
              f"{d['p10']:7.3f} {d['p90']:7.3f} {d['max']:8.3f}")
    print(f"多发病灶（连通域>=2）占比：{stats['n_comp_ge2_pct']}%")

    ok = ~np.isnan(A) & ~np.isnan(B)
    r_ab = float(np.corrcoef(A[ok], B[ok])[0, 1]) if ok.sum() > 10 else float("nan")
    r_area = float(np.corrcoef(np.log10(np.clip(area[ok], 1, None)), B[ok])[0, 1])
    r_abbox = float(np.corrcoef(A_b[ok], B[ok])[0, 1])
    print(f"\nA(整体) vs B：Pearson r = {r_ab:.3f}   |  A(外接框) vs B：r = {r_abbox:.3f}")
    print(f"B vs log(面积)：r = {r_area:.3f}  （越负说明小病灶 B 被系统高估得越厉害）")

    stats["corr_A_B"] = round(r_ab, 4)
    stats["corr_Abbox_B"] = round(r_abbox, 4)
    stats["corr_logarea_B"] = round(r_area, 4)
    stats["split"] = args.split
    stats["n_total"] = len(rows)
    stats["note"] = "A=180°旋转重叠度损失；B=P²/4πA；多发病灶形状只取最大连通域"
    with open(OUTPUT_DIR / f"feature_AB_{args.split}_summary.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"汇总 -> {OUTPUT_DIR / f'feature_AB_{args.split}_summary.json'}")

    plot_dist(rows, PREVIEW_DIR / f"feature_AB_dist_{args.split}.png")


if __name__ == "__main__":
    main()
