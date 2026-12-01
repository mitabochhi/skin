"""
第 2 步：传统基线 —— Otsu 阈值分割

思路
----
皮肤镜图像中病变区域通常比周围皮肤深（黑色素沉积）。
对灰度图做 Otsu 自动阈值可以把"暗区（病变）"和"亮区（皮肤）"分开。

流程
----
1. 读 256x256 原图（data/processed/{split}/images）
2. BGR->灰度 -> 3x3 高斯去噪（皮肤镜噪声敏感，Otsu 前必须平滑）
3. Otsu 自动阈值二值化
4. 形态学开运算去掉孤立小点 + 闭运算填补掩膜内部小洞
5. 保留最大连通域（皮肤镜图中病变只有一个主目标）
6. 与 GT 掩膜逐张算 IoU / Dice
7. 落盘：
   - outputs/otsu_masks/{split}/*.png
   - outputs/otsu_metrics.csv          （逐张指标，便于误差分析）
   - outputs/otsu_summary.json         （汇总：IoU/Dice 均值、FPS）
   - outputs/previews/otsu_vis.png     （原图/GT/Otsu 对比网格）

用法
----
    python src/02_otsu_baseline.py                 # 默认在 val 上评估
    python src/02_otsu_baseline.py --split test    # 在官方验证集上评估
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import IMG_SIZE, OUTPUT_DIR, OTSU_MASK_DIR, RANDOM_SEED  # noqa: E402
from src.otsu_lib import iou_dice, otsu_segment  # noqa: E402
from src.pipeline_utils import overlay_mask, read_image, read_mask, to_3ch  # noqa: E402


# ============================================================
# 主流程
# ============================================================
def run_split(split: str) -> dict:
    """对一个 split 跑 Otsu，保存掩膜 + 逐张指标 + 汇总。"""
    from configs.config import PROCESSED_DIR  # 局部导入避免循环

    img_dir = PROCESSED_DIR / split / "images"
    gt_dir = PROCESSED_DIR / split / "masks"
    out_dir = OTSU_MASK_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)

    split_file = PROJECT_ROOT / "data" / "splits" / f"{split}.txt"
    stems = [ln.strip() for ln in split_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[{split}] 样本数 {len(stems)}")

    rows = []
    ious, dices, times = [], [], []
    for n, stem in enumerate(stems, 1):
        img = read_image(img_dir / f"{stem}.jpg")
        gt = read_mask(gt_dir / f"{stem}.png")

        t0 = time.perf_counter()
        pred = otsu_segment(img)
        dt = time.perf_counter() - t0

        iou, dice = iou_dice(pred, gt)
        ious.append(iou)
        dices.append(dice)
        times.append(dt)

        # 掩膜落盘为 0/255 PNG
        cv2.imwrite(str(out_dir / f"{stem}.png"), (pred * 255))

        rows.append({"stem": stem, "iou": round(iou, 4), "dice": round(dice, 4),
                     "gt_area": float(gt.mean()), "pred_area": float(pred.mean()),
                     "time_ms": round(dt * 1000, 2)})

        if n % 200 == 0 or n == len(stems):
            print(f"  {n}/{len(stems)}  IoU均值={np.mean(ious):.4f} Dice均值={np.mean(dices):.4f}")

    iou_mean, dice_mean = float(np.mean(ious)), float(np.mean(dices))
    fps = 1.0 / float(np.mean(times))

    # ---- 逐张指标 CSV ----
    metrics_csv = OUTPUT_DIR / f"otsu_metrics_{split}.csv"
    with open(metrics_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- 汇总 ----
    summary = {
        "method": "Otsu",
        "split": split,
        "seed": RANDOM_SEED,
        "img_size": IMG_SIZE,
        "num_samples": len(stems),
        "iou_mean": round(iou_mean, 4),
        "dice_mean": round(dice_mean, 4),
        "fps": round(fps, 1),
        "latency_ms": round(float(np.mean(times)) * 1000, 2),
        "mask_dir": str(out_dir),
        "metrics_csv": str(metrics_csv),
    }
    with open(OUTPUT_DIR / f"otsu_summary_{split}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[{split}] Otsu 结果: IoU={iou_mean:.4f}  Dice={dice_mean:.4f}  "
          f"FPS={fps:.1f}  ({len(stems)} 张)")
    print(f"  逐张指标 -> {metrics_csv}")

    return {"summary": summary, "rows": rows}


def save_vis(rows: list[dict], split: str, n: int = 6) -> None:
    """网格可视化：原图 / GT / Otsu 叠加。取 IoU 最高、最低各一半，便于看好与坏。"""
    rows_sorted = sorted(rows, key=lambda r: r["iou"])
    picks = rows_sorted[: n // 2] + rows_sorted[-(n - n // 2):]  # 差的 + 好的

    from configs.config import PROCESSED_DIR
    vis_dir = OUTPUT_DIR / "previews"
    vis_dir.mkdir(parents=True, exist_ok=True)

    cells = []
    for r in picks:
        stem = r["stem"]
        img = read_image(PROCESSED_DIR / split / "images" / f"{stem}.jpg")
        gt = read_mask(PROCESSED_DIR / split / "masks" / f"{stem}.png")
        pred = read_mask(OTSU_MASK_DIR / split / f"{stem}.png")
        row = np.hstack([img, to_3ch(gt), overlay_mask(img, pred)])
        # 顶部写 IoU 值
        cv2.putText(row, f"IoU={r['iou']:.3f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cells.append(row)
    vis_path = vis_dir / f"otsu_vis_{split}.png"
    cv2.imwrite(str(vis_path), cv2.cvtColor(np.vstack(cells), cv2.COLOR_RGB2BGR))
    print(f"  可视化（最差+最好各半） -> {vis_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    args = ap.parse_args()

    print("=" * 66)
    print(f"Otsu 传统基线 | split={args.split}")
    print("=" * 66)
    result = run_split(args.split)
    save_vis(result["rows"], args.split)
    print("\n下一步：python src/03_train_unet.py")


if __name__ == "__main__":
    main()
