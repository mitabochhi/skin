"""
第 25 步：样本测试 —— 随机抽 val 样本，系统结果与官方数据逐张对比

用途：回答"用过样本测试了吗"。脚本自动完成三件事：
  1. 固定种子随机抽 N 张 val 图（这些图同时有官方手工标注掩膜与官方良恶性标签）；
  2. 每张跑完整系统：分割 → 门控 → 形态分析（ABCD+新特征）→ 分类；
  3. 与官方数据逐张对比，落盘两张口径：
     - 分割对比：系统掩膜 vs 官方手工标注掩膜 → 重合度 IoU / Dice
     - 分类对比：系统判类 vs 官方良恶性标签（ISIC 2017 Task3）→ 对 / 错

结果只报数字，不做解读。
输出：
    outputs/样本测试/逐张对比.csv
    outputs/样本测试/汇总.md
    outputs/样本测试/{stem}_seg.png / {stem}_analysis.png（每张分割图与指标图）

用法：
    python src/25_sample_test.py                # 默认抽 20 张（单模型，无 TTA）
    python src/25_sample_test.py --n 10         # 抽 10 张，更快
    python src/25_sample_test.py --tta          # 开 TTA（慢，精度略高）
"""
from __future__ import annotations

import argparse
import importlib.util
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import OUTPUT_DIR, PROCESSED_DIR  # noqa: E402
from src import lesion_analysis as la  # noqa: E402
from src import lesion_visuals as lv  # noqa: E402
from src.lesion_classifier import classify  # noqa: E402
from src.quality_gate import gate  # noqa: E402
from src.pipeline_utils import read_image  # noqa: E402

LABEL_DIR = Path(r"E:\Desktop\ISIC_2018_Task_1\ISIC2017_ClassLabels")
MAIN_THR = 0.5
SEED = 42


def load_demo_module():
    """把 05_demo_cli.py（文件名以数字开头）按模块加载，复用其模型与推理。"""
    spec = importlib.util.spec_from_file_location(
        "demo_cli", PROJECT_ROOT / "src" / "05_demo_cli.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="抽样张数（默认 20）")
    ap.add_argument("--tta", action="store_true", help="开 TTA（默认关，演示口径）")
    args = ap.parse_args()

    out_dir = OUTPUT_DIR / "样本测试"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 官方标签（ISIC 2017 Task3：melanoma=1 恶性 / 0 良性）----
    # 三个官方标注文件合并（训练/验证/测试集标注），最大化 val 覆盖
    lab_map = {}
    for csv in sorted(LABEL_DIR.glob("*Part3*.csv")):
        lab = pd.read_csv(csv)
        lab["image_id"] = lab["image_id"].str.replace(".jpg", "", regex=False)
        mel_col = "melanoma" if "melanoma" in lab.columns else lab.columns[1]
        lab_map.update(dict(zip(lab["image_id"], lab[mel_col].astype(int))))

    # ---- 固定种子抽样（重跑不漂移）----
    img_dir = PROCESSED_DIR / "val" / "images"
    all_stems = sorted(p.stem for p in img_dir.glob("*.jpg") if p.stem in lab_map)
    rng = random.Random(SEED)
    picks = sorted(rng.sample(all_stems, min(args.n, len(all_stems))))
    print(f"官方标签覆盖 val {len(all_stems)} 张；本次随机抽 {len(picks)} 张（seed={SEED}）")

    # ---- 模型（与 start_demo.bat --single-model 同口径）----
    dc = load_demo_module()
    dc.load_model(use_bnd=False)
    print("模式：单模型 + TTA" if args.tta else "模式：单模型，无 TTA（演示口径）\n")

    rows = []
    for i, stem in enumerate(picks, 1):
        img_path = img_dir / f"{stem}.jpg"
        gt_path = PROCESSED_DIR / "val" / "masks" / f"{stem}.png"
        img = read_image(img_path)
        pred, ms = dc.predict(img, use_tta=args.tta)
        img_r, _ = dc.resize_pair(img, np.zeros(img.shape[:2], np.uint8), dc.IMG_SIZE)
        pred = (pred > 0).astype(np.uint8)

        # 分割对比：官方手工标注掩膜
        gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        _, gt_r = dc.resize_pair(img, gt, dc.IMG_SIZE)
        if gt_r.ndim == 3:
            gt_r = gt_r[..., 0]
        iou, dice = dc.iou_dice(pred, gt_r)

        # 门控 + 形态分析 + 分类
        g = gate(img_r, pred)
        ana = la.analyze(img_r, pred)
        cls = classify(img_r, pred, ana["values"])
        sys_label = cls["label"] if cls else "未输出"
        p_mal = cls.get("prob") if cls else None
        off_label = "恶性" if lab_map[stem] == 1 else "良性"
        if cls is None:
            hit = "—"          # 特征不齐（如病灶过小），不计入一致率
        else:
            hit = "✓" if sys_label == off_label else "✗"

        # 指标图 + 分割图
        lv.draw_analysis_fig(img_r, pred, ana, str(out_dir / f"{stem}_analysis.png"))
        from src.pipeline_utils import save_rgb  # noqa: E402
        save_rgb(out_dir / f"{stem}_seg.png", lv.seg_image(img_r, pred))

        rows.append({
            "样本": stem,
            "官方标签": off_label,
            "系统判类": sys_label,
            "恶性概率": None if p_mal is None else round(float(p_mal), 3),
            "判类对错": hit,
            "分割重合度IoU": round(float(iou), 4),
            "Dice": round(float(dice), 4),
            "门控": g["level"],
            "A不对称": ana["values"]["asym"],
            "B轴比": ana["values"]["ellip"],
            "B锐度": round(ana["values"]["bgrad"], 1),
            "C色度": ana["values"]["c_hetero"],
            "D相对径": ana["values"]["diam_rel"],
            "E纹理": round(ana["values"]["tex"], 3),
            "F过渡带": round(ana["values"]["bz"], 3),
        })
        print(f"  [{i:>2}/{len(picks)}] {stem}  官方={off_label} 系统={sys_label} {hit}  "
              f"IoU={iou:.3f}  门控={g['level']}")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "逐张对比.csv", index=False, encoding="utf-8-sig")

    # ---- 汇总（只报数字）----
    scored = df[df["判类对错"] != "—"]
    n_ok = int((scored["判类对错"] == "✓").sum())
    n_none = int((df["判类对错"] == "—").sum())
    mel = scored[scored["官方标签"] == "恶性"]
    ben = scored[scored["官方标签"] == "良性"]
    lines = [
        "# 样本测试汇总（系统输出 vs 官方数据）",
        "",
        f"- 抽样：val 集随机 {len(df)} 张（seed=42，可复现），模型单模型无 TTA（演示口径）",
        f"- 分割对比：系统掩膜 vs 官方手工标注掩膜，重合度 IoU 均值 "
        f"{df['分割重合度IoU'].mean():.4f}（最低 {df['分割重合度IoU'].min():.4f}）",
        f"- 分类对比：系统判类 vs 官方良恶性标签，可判 {len(scored)} 张中 {n_ok} 张一致",
        f"  - 恶性 {len(mel)} 张：系统判对 {int((mel['判类对错'] == '✓').sum())} 张",
        f"  - 良性 {len(ben)} 张：系统判对 {int((ben['判类对错'] == '✓').sum())} 张",
        f"  - 未输出 {n_none} 张（特征不齐，如病灶过小，不计入一致率）",
        f"- 门控分布：{df['门控'].value_counts().to_dict()}",
        "",
        "逐张明细：逐张对比.csv；每张的分割图（_seg.png）与指标分析图（_analysis.png）在本目录。",
    ]
    (out_dir / "汇总.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\n全部输出 → {out_dir}")


if __name__ == "__main__":
    main()
