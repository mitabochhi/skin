"""
第 24 步：两项新特征（E 纹理 / F 过渡带）的阈值标定与有效性验证

新特征（2026-11 本周新增，数据来源仅图像 + 掩膜，ISIC Task1 无临床元数据）：
    E tex  纹理粗细   病灶内 LBP(8,1,uniform) 非均匀模式占比，越高越粗乱
    F bz   过渡带杂乱 边界过渡带内梯度幅值变异系数 std/mean，越高越乱

标定口径与 ABCD 一致：val 519 张"预测掩膜"三分位（33% / 67%）。
验证口径与 19 号脚本一致：同一张图分别用预测掩膜与 GT 掩膜计算，
看 Spearman ρ（预测侧能否可靠恢复该量）与三档一致率。

用法：
    python src/24_calibrate_new_features.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import OUTPUT_DIR, PROCESSED_DIR  # noqa: E402
from src.pipeline_utils import read_image  # noqa: E402
from src import lesion_analysis as la  # noqa: E402

MAIN_THR = 0.5
NEW_KEYS = ("tex", "bz")


def load_val():
    probs = np.load(OUTPUT_DIR / "unet_probs_val_best.npy")
    stems = [s.strip() for s in (OUTPUT_DIR / "val_stems.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    if probs.dtype == np.uint8:
        probs = probs.astype(np.float32) / 255.0
    elif probs.max() > 1.5:
        probs = probs.astype(np.float32) / 255.0
    return probs.astype(np.float32), stems


def main():
    probs, stems = load_val()
    print(f"val 张数 = {len(stems)}")

    rows = []
    for i, stem in enumerate(stems):
        img_path = PROCESSED_DIR / "val" / "images" / f"{stem}.jpg"
        gt_path = PROCESSED_DIR / "val" / "masks" / f"{stem}.png"
        if not img_path.exists():
            continue
        img = read_image(img_path)
        pred = (probs[i] > MAIN_THR).astype(np.uint8)
        if pred.sum() < 30:
            continue
        row = {"stem": stem}
        for k in NEW_KEYS:
            row[f"{k}_pred"] = getattr(la, f"_{'tex_rough' if k == 'tex' else 'border_busy'}")(img, pred)
        if gt_path.exists():
            gt = (read_image(gt_path)[..., 0] > 127).astype(np.uint8) if read_image(gt_path).ndim == 3 \
                else (np.load(gt_path) if gt_path.suffix == ".npy" else None)
            if gt is None:
                import cv2
                gt = (cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
            for k in NEW_KEYS:
                row[f"{k}_gt"] = getattr(la, f"_{'tex_rough' if k == 'tex' else 'border_busy'}")(img, gt)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "new_features_val.csv", index=False, encoding="utf-8-sig")
    print(f"有效样本 = {len(df)}  → outputs/new_features_val.csv\n")

    # ---- 三分位标定（预测掩膜口径，与 ABCD 一致）----
    print("=" * 66)
    print(f"{'特征':<8}{'q33':>10}{'中位':>10}{'q67':>10}{'最小':>9}{'最大':>9}")
    print("-" * 66)
    cuts = {}
    for k in NEW_KEYS:
        s = df[f"{k}_pred"].replace([np.inf, -np.inf], np.nan).dropna()
        q33, med, q67 = s.quantile(0.33), s.median(), s.quantile(0.67)
        print(f"{k:<8}{q33:>10.3f}{med:>10.3f}{q67:>10.3f}{s.min():>9.3f}{s.max():>9.3f}")
        cuts[k] = (round(float(q33), 3), round(float(q67), 3))
    print("=" * 66)
    print("\n覆盖 lesion_analysis.CUTS：")
    for k, (a, b) in cuts.items():
        print(f'    "{k}": ({a}, {b}),')

    # ---- 预测 vs GT 双口径验证（19 号脚本同口径）----
    print("\n预测掩膜 vs GT 掩膜（同一张图两个口径各算一遍）：")
    for k in NEW_KEYS:
        sub = df.dropna(subset=[f"{k}_pred", f"{k}_gt"])
        if len(sub) < 10:
            print(f"  {k}: GT 样本不足，跳过")
            continue
        rho = spearmanr(sub[f"{k}_pred"], sub[f"{k}_gt"]).statistic
        la.CUTS.update(cuts)
        gp = [la._grade(k, v) for v in sub[f"{k}_pred"]]
        gg = [la._grade(k, v) for v in sub[f"{k}_gt"]]
        agree = np.mean([a == b for a, b in zip(gp, gg)]) * 100
        adj = np.mean([abs("低中高".index(a) - "低中高".index(b)) <= 1 for a, b in zip(gp, gg)]) * 100
        print(f"  {k}: Spearman ρ = {rho:.3f}  |  三档一致率 {agree:.1f}%  相邻档一致率 {adj:.1f}%  (n={len(sub)})")

    # ---- 分级分布 ----
    la.CUTS.update(cuts)
    print("\n分级分布（新阈值，预测掩膜口径）：")
    for k in NEW_KEYS:
        g = pd.Series([la._grade(k, v) for v in df[f"{k}_pred"]]).value_counts()
        print(f"  {k:<5} 低 {g.get('低', 0):>3}  中 {g.get('中', 0):>3}  高 {g.get('高', 0):>3}")


if __name__ == "__main__":
    main()
