"""
第 18 步：病灶 ABCD 四维分级的阈值标定

lesion_analysis 的分级阈值不能拍脑袋，用 ISIC val 519 张预测掩膜的分布
按三分位（33% / 67%）切档，保证"低/中/高"在这批数据上各占约三分之一。

同时输出分布表与示例卡片，供报告使用。

用法：
    python src/18_calibrate_lesion.py              # 标定 + 打印
    python src/18_calibrate_lesion.py --cards 6    # 另存 6 张示例卡片
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import OUTPUT_DIR, PROCESSED_DIR, PREVIEW_DIR  # noqa: E402
from src.pipeline_utils import read_image  # noqa: E402
from src import lesion_analysis as la  # noqa: E402

MAIN_THR = 0.5
KEYS = ("asym", "ellip", "bgrad", "c_hetero", "diam_rel")


def load_val():
    probs = np.load(OUTPUT_DIR / "unet_probs_val_best.npy")
    stems = [s.strip() for s in (OUTPUT_DIR / "val_stems.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    # 概率缓存可能是 uint8(0-255)，统一归一到 0-1
    if probs.dtype == np.uint8:
        probs = probs.astype(np.float32) / 255.0
    elif probs.max() > 1.5:
        probs = probs.astype(np.float32) / 255.0
    return probs.astype(np.float32), stems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", type=int, default=0, help="另存 N 张示例卡片")
    args = ap.parse_args()

    probs, stems = load_val()
    print(f"val 张数 = {len(stems)}, probs shape = {probs.shape}, dtype={probs.dtype}")

    rows = []
    for i, stem in enumerate(stems):
        img_path = PROCESSED_DIR / "val" / "images" / f"{stem}.jpg"
        if not img_path.exists():
            continue
        img = read_image(img_path)
        mask = (probs[i] > MAIN_THR).astype(np.uint8)
        if mask.sum() < 30:
            continue
        res = la.analyze(img, mask)
        row = {"stem": stem, **{k: res["values"][k] for k in KEYS},
               "diam_px": res["values"]["diam_px"],
               "contrast": res["values"]["contrast"],
               "area_rel": res["values"]["area_rel"]}
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "lesion_abcd_val.csv", index=False, encoding="utf-8-sig")
    print(f"有效样本 = {len(df)}  → outputs/lesion_abcd_val.csv\n")

    print("=" * 66)
    print(f"{'维度':<10}{'q33':>10}{'中位':>10}{'q67':>10}{'最小':>9}{'最大':>9}")
    print("-" * 66)
    cuts = {}
    for k in KEYS:
        s = df[k].replace([np.inf, -np.inf], np.nan).dropna()
        q33, med, q67 = s.quantile(0.33), s.median(), s.quantile(0.67)
        print(f"{k:<10}{q33:>10.3f}{med:>10.3f}{q67:>10.3f}{s.min():>9.3f}{s.max():>9.3f}")
        cuts[k] = (round(float(q33), 3), round(float(q67), 3))
    print("=" * 66)
    print("\n可直接覆盖 lesion_analysis.CUTS：")
    print("CUTS = {")
    for k, (a, b) in cuts.items():
        print(f'    "{k}": ({a}, {b}),')
    print("}")

    # 分级后各档样本数（用新阈值）
    la.CUTS.update(cuts)
    print("\n分级分布（新阈值）：")
    for k in KEYS:
        g = [la._grade(k, v) for v in df[k]]
        vc = pd.Series(g).value_counts()
        print(f"  {k:<9} 低 {vc.get('低',0):>3}  中 {vc.get('中',0):>3}  高 {vc.get('高',0):>3}")

    # 示例卡片：按维度取极端样本，覆盖不同形态（比按单维排序切 5 段更有针对性）
    if args.cards > 0:
        out_dir = PREVIEW_DIR / "lesion_cards"
        out_dir.mkdir(parents=True, exist_ok=True)
        cand = [("asym", True, "对称"), ("asym", False, "不对称"),
                ("bgrad", False, "边界锐利"), ("bgrad", True, "边界模糊"),
                ("c_hetero", False, "颜色混杂"), ("ellip", False, "明显拉长")]
        picks, seen = [], set()
        for col, take_min, tag in cand:
            s = df[col].replace([np.inf, -np.inf], np.nan).dropna()
            if s.empty:
                continue
            ri = s.idxmin() if take_min else s.idxmax()
            if ri in seen:
                continue
            seen.add(ri)
            picks.append((ri, tag))
            if len(picks) >= args.cards:
                break
        for j, (ri, tag) in enumerate(picks, 1):
            stem = df.loc[ri, "stem"]
            img = read_image(PROCESSED_DIR / "val" / "images" / f"{stem}.jpg")
            ii = stems.index(stem)
            mask = (probs[ii] > MAIN_THR).astype(np.uint8)
            res = la.analyze(img, mask)
            path = out_dir / f"{j:02d}_{tag}_{stem}.png"
            la.draw_card(img, mask, res, str(path))
            print(f"  卡片 → {path.name}  |  {res['summary']}")
        print(f"\n卡片目录：{out_dir}")


if __name__ == "__main__":
    main()
