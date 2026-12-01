"""
本周任务①：病灶颜色异质度特征 C —— 用「图内相对量」规避白平衡

为什么这么定义（口径先行）
------------------------
ABCD 里的 C（颜色不均一）文献常用"病灶内颜色种类数/方差"，但绝对色度依赖设备白平衡——
不同光源/相机拍的同一病灶，数值会差一截（这也是 A、B 先做、C 缓做的原因）。
解决思路：不测绝对颜色，测**病灶内相对周围皮肤的色度散布比**——

    C = hetero_in / hetero_out

    hetero_in  ：病灶内（腐蚀 5px 核，避开边界混合像素）各像素在 Lab 色度平面
                 (a*, b*) 到病灶中位色 (a0, b0) 的欧氏距离的均值
    hetero_out ：周围皮肤环（dilate 15px 减 dilate 3px，同 06 步代理量口径）同口径计算

同一张图里白平衡漂移对分子分母同向作用，比值基本不受影响；病灶颜色越杂，
相对周围皮肤的散布越大，C 越大。辅助口径 C_lab 用完整 Lab 三通道（含明度，
受皮肤纹理/阴影影响更大），主辅相关性会一并体检。

多发病灶只取最大连通域（与 07 步 A/B 口径一致）。

用法
----
    python src/12_feature_c.py              # 全量 val 519 张
    python src/12_feature_c.py --limit 50   # 调试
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
from src.pipeline_utils import read_image  # noqa: E402

PREVIEW_DIR = OUTPUT_DIR / "previews"
MIN_AREA_PX = 30          # 与 07 步一致：太小记 NaN


# ============================================================
# C：颜色异质度（图内相对量）
# ============================================================
def _lab_chroma(img_rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 (H,W,3) -> Lab float32 (H,W,3)，OpenCV 的 L∈[0,255]、a/b∈[~-127,127]。"""
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    # OpenCV 的 a/b 通道偏移 +128，先减回中心 0，避免算距离时带常数漂移
    lab[..., 1] -= 128.0
    lab[..., 2] -= 128.0
    return lab


def _hetero(lab: np.ndarray, region: np.ndarray, mode: str) -> float:
    """区域内像素到该区域中位色的平均欧氏距离。mode: 'chroma'(a,b) | 'lab'(L,a,b)。"""
    px = lab[region > 0]
    if px.shape[0] < MIN_AREA_PX:
        return float("nan")
    feats = px[:, 1:] if mode == "chroma" else px
    med = np.median(feats, axis=0)
    return float(np.mean(np.linalg.norm(feats - med, axis=1)))


def color_hetero(img_rgb: np.ndarray, mask01: np.ndarray) -> dict:
    """病灶内 vs 周围皮肤环的色度散布比。多发病灶只取最大连通域。"""
    m = (mask01 > 0).astype(np.uint8)
    if int(m.sum()) < MIN_AREA_PX:
        return dict(c_hetero=np.nan, hetero_in=np.nan, hetero_out=np.nan,
                    c_lab=np.nan, inner_px=0)

    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) if n_comp > 1 else 0
    comp = (labels == largest).astype(np.uint8) if n_comp > 1 else m

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    inner = cv2.erode(comp, k5)
    ring = ((cv2.dilate(comp, k15) > 0) & (cv2.dilate(comp, k3) == 0)).astype(np.uint8)

    lab = _lab_chroma(img_rgb)
    h_in_ab = _hetero(lab, inner, "chroma")
    h_out_ab = _hetero(lab, ring, "chroma")
    h_in_lab = _hetero(lab, inner, "lab")
    h_out_lab = _hetero(lab, ring, "lab")

    # 主口径 C：色度(a,b)；分母加 eps 防爆炸，周围皮肤近乎均匀时 C 会很大——这正是"病灶比皮肤花"的信号
    c_ab = h_in_ab / (h_out_ab + 0.5)
    c_lab = h_in_lab / (h_out_lab + 0.5)
    return dict(c_hetero=float(c_ab), hetero_in=float(h_in_ab),
                hetero_out=float(h_out_ab), c_lab=float(c_lab),
                inner_px=int((inner > 0).sum()))


# ============================================================
# 统计与出图（复用 07 的 describe / 画图风格）
# ============================================================
def describe(v: np.ndarray) -> dict:
    v = v[~np.isnan(v)]
    if v.size == 0:
        return {}
    return {"n": int(v.size), "mean": round(float(v.mean()), 4),
            "std": round(float(v.std()), 4),
            "p10": round(float(np.percentile(v, 10)), 4),
            "median": round(float(np.percentile(v, 50)), 4),
            "p90": round(float(np.percentile(v, 90)), 4),
            "max": round(float(v.max()), 4)}


def plot_dist(rows, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    BLUE, DEEP, MID, RED = "#1E4FA8", "#0E3F8C", "#3D7BD9", "#D9534F"
    C = np.array([r["c_hetero"] for r in rows], dtype=np.float32)
    CL = np.array([r["c_lab"] for r in rows], dtype=np.float32)
    A = np.array([r["asym"] for r in rows], dtype=np.float32)
    B = np.array([r["compact"] for r in rows], dtype=np.float32)
    area = np.array([r["area_px"] for r in rows], dtype=np.float32)
    ok = ~np.isnan(C) & ~np.isnan(A) & ~np.isnan(B)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), dpi=200)

    # 1) C 分布
    ax = axes[0, 0]
    c_ok = C[ok]
    x_cap = float(np.percentile(c_ok, 98))
    ax.hist(np.clip(c_ok, None, x_cap), bins=36, color=BLUE, alpha=0.85, edgecolor="white")
    med = np.median(c_ok)
    ax.axvline(med, color=RED, ls="--", lw=1.6)
    ax.text(med, ax.get_ylim()[1] * 0.9, f" 中位数 {med:.2f}", color=RED, fontsize=10)
    ax.set_xlabel("C 颜色异质度（病灶内/周围皮肤 色度散布比）", fontsize=10.5)
    ax.set_ylabel("样本数", fontsize=10.5)
    ax.set_title(f"C 颜色异质度分布（n={int(ok.sum())}，x 截到 p98={x_cap:.1f}）",
                 fontsize=12, color=DEEP)

    # 2) C-A 相关
    ax = axes[0, 1]
    ax.scatter(A[ok], C[ok], s=9, color=BLUE, alpha=0.45, edgecolors="none")
    r = float(np.corrcoef(A[ok], C[ok])[0, 1])
    ax.text(0.04, 0.92, f"与 A 的 r = {r:.2f}", transform=ax.transAxes,
            fontsize=10.5, color=DEEP)
    ax.set_xlabel("A 不对称性", fontsize=10.5)
    ax.set_ylabel("C 颜色异质度", fontsize=10.5)
    ax.set_title("C 与 A：应相关但不冗余", fontsize=12, color=DEEP)

    # 3) C-B 相关
    ax = axes[1, 0]
    ax.scatter(B[ok], C[ok], s=9, color=MID, alpha=0.45, edgecolors="none")
    r_b = float(np.corrcoef(B[ok], C[ok])[0, 1])
    ax.text(0.04, 0.92, f"与 B 的 r = {r_b:.2f}", transform=ax.transAxes,
            fontsize=10.5, color=DEEP)
    ax.set_xlabel("B 边界不规则度", fontsize=10.5)
    ax.set_ylabel("C 颜色异质度", fontsize=10.5)
    ax.set_title("C 与 B", fontsize=12, color=DEEP)

    # 4) C 的面积依赖性 + 主辅口径一致性
    ax = axes[1, 1]
    ax.scatter(area[ok], C[ok], s=9, color=MID, alpha=0.45, edgecolors="none")
    la = np.log10(np.clip(area[ok], 1, None))
    r_area = float(np.corrcoef(la, C[ok])[0, 1])
    r_cl = float(np.corrcoef(C[ok], CL[ok])[0, 1])
    ax.set_xscale("log")
    ax.text(0.04, 0.92, f"与 log(面积) r = {r_area:.2f}\nC(色度) vs C(Lab) r = {r_cl:.2f}",
            transform=ax.transAxes, fontsize=10.5, color=DEEP)
    ax.set_xlabel("病灶面积（像素，对数轴）", fontsize=10.5)
    ax.set_ylabel("C 颜色异质度", fontsize=10.5)
    ax.set_title("C 的面积依赖性与口径一致性", fontsize=12, color=DEEP)

    for a in axes.ravel():
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.grid(alpha=0.2, ls=":")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"分布图 -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张（调试用）")
    args = ap.parse_args()

    stems = [ln.strip() for ln in (SPLIT_DIR / f"{args.split}.txt")
             .read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit:
        stems = stems[: args.limit]
    img_dir = PROCESSED_DIR / args.split / "images"
    mask_dir = PROCESSED_DIR / args.split / "masks"

    # A/B 特征已有现成 csv，直接读进来一起体检，不用重算
    ab_csv = OUTPUT_DIR / f"feature_AB_{args.split}.csv"
    ab = {}
    if ab_csv.exists():
        import pandas as pd
        df = pd.read_csv(ab_csv)
        ab = {r["stem"]: r for _, r in df.iterrows()}
        print(f"已载入 A/B 特征 {len(ab)} 条（{ab_csv.name}）")

    print("=" * 70)
    print(f"C 颜色异质度量化 | split={args.split} n={len(stems)} | 尺寸 {IMG_SIZE}×{IMG_SIZE}")
    print("=" * 70)

    rows = []
    for i, stem in enumerate(stems, 1):
        img = read_image(img_dir / f"{stem}.jpg")
        m = cv2.imread(str(mask_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        if m is None:
            print(f"  [跳过] 掩膜缺失 {stem}")
            continue
        mask01 = (m > 127).astype(np.uint8)
        cf = color_hetero(img, mask01)
        r = dict(stem=stem, **cf)
        if stem in ab:
            r.update(asym=float(ab[stem]["asym"]), compact=float(ab[stem]["compact"]),
                     solidity=float(ab[stem]["solidity"]), area_px=float(ab[stem]["area_px"]))
        rows.append(r)
        if i % 150 == 0:
            print(f"  {i}/{len(stems)}")

    # ---- 逐样本表 ----
    csv_path = OUTPUT_DIR / f"feature_C_{args.split}.csv"
    fields = ["stem", "c_hetero", "hetero_in", "hetero_out", "c_lab", "inner_px",
              "asym", "compact", "solidity", "area_px"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k, ""))
                        for k in fields})
    print(f"\n逐样本特征 -> {csv_path}")

    # ---- 描述统计与体检 ----
    C = np.array([r["c_hetero"] for r in rows], dtype=np.float32)
    CL = np.array([r["c_lab"] for r in rows], dtype=np.float32)
    HI = np.array([r["hetero_in"] for r in rows], dtype=np.float32)
    HO = np.array([r["hetero_out"] for r in rows], dtype=np.float32)

    stats = {"c_hetero": describe(C), "c_lab": describe(CL),
             "hetero_in": describe(HI), "hetero_out": describe(HO)}
    print("\n描述统计：")
    print(f"{'量':12s} {'n':>4s} {'mean':>7s} {'median':>7s} {'p10':>7s} {'p90':>7s} {'max':>8s}")
    for k in ["c_hetero", "c_lab", "hetero_in", "hetero_out"]:
        d = stats[k]
        print(f"{k:12s} {d['n']:4d} {d['mean']:7.3f} {d['median']:7.3f} "
              f"{d['p10']:7.3f} {d['p90']:7.3f} {d['max']:8.3f}")

    have_ab = [r for r in rows if "asym" in r and not np.isnan(r.get("asym", np.nan))
               and not np.isnan(r["c_hetero"])]
    summary = {"split": args.split, "n_total": len(rows),
               "note": "C=病灶内/周围皮肤 色度(a,b)散布比；异质度=到区域中位色的平均欧氏距离"}
    if len(have_ab) > 10:
        c_ = np.array([r["c_hetero"] for r in have_ab])
        a_ = np.array([r["asym"] for r in have_ab])
        b_ = np.array([r["compact"] for r in have_ab])
        ar_ = np.array([r["area_px"] for r in have_ab])
        r_a = float(np.corrcoef(a_, c_)[0, 1])
        r_b = float(np.corrcoef(b_, c_)[0, 1])
        r_ar = float(np.corrcoef(np.log10(np.clip(ar_, 1, None)), c_)[0, 1])
        r_cl = float(np.corrcoef(c_, np.array([r["c_lab"] for r in have_ab]))[0, 1])
        print(f"\n体检：C vs A r={r_a:.3f} | C vs B r={r_b:.3f} | "
              f"C vs log(面积) r={r_ar:.3f} | C(色度) vs C(Lab) r={r_cl:.3f}")
        summary.update(corr_C_A=round(r_a, 4), corr_C_B=round(r_b, 4),
                       corr_logarea_C=round(r_ar, 4), corr_C_chroma_lab=round(r_cl, 4),
                       n_with_AB=len(have_ab))
    with open(OUTPUT_DIR / f"feature_C_{args.split}_summary.json", "w", encoding="utf-8") as f:
        json.dump({**stats, **summary}, f, indent=2, ensure_ascii=False)
    print(f"汇总 -> {OUTPUT_DIR / f'feature_C_{args.split}_summary.json'}")

    if len(have_ab) > 10:
        plot_dist([r for r in rows if "asym" in r],
                  PREVIEW_DIR / f"feature_C_dist_{args.split}.png")


if __name__ == "__main__":
    main()
