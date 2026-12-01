"""
第 19 步：病灶形态学分析（ABCD）的效果验证

要回答两个问题，一个都不能少：

Q1 准不准 —— 分析建在预测掩膜上，预测掩膜本身有 16% 的边界误差。
   如果换成 GT 掩膜，四个维度和分级会不会垮？
   指标：Spearman ρ（排序一致）、MAE（数值偏差）、
        严格一致率 / 相邻容忍一致率(±1档) / 二档一致率。

Q2 有没有增量 —— ABCD 是不是把门控（对比度分档）又算了一遍？
   检验：固定门控档位后，各形态档的 IoU 是否仍有差异。
   无差异 → 描述的是病灶形态、与分割难度正交 → 增量信息。
   强相关  → 只是换个说法讲同一件事。

用法：
    python src/19_test_lesion.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import OUTPUT_DIR, PROCESSED_DIR  # noqa: E402
from src.pipeline_utils import read_image, read_mask  # noqa: E402
from src import lesion_analysis as la  # noqa: E402

MAIN_THR = 0.5
KEYS = ("asym", "ellip", "bgrad", "c_hetero", "diam_rel")
CN = {"asym": "A 不对称", "ellip": "B 形状(椭圆比)", "bgrad": "B 边界锐度",
      "c_hetero": "C 颜色", "diam_rel": "D 尺寸"}
LV = {"低": 0, "中": 1, "高": 2}


def iou(a, b):
    a, b = a > 0, b > 0
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else np.nan


def tags(grades):
    """与 analyze() 的 summary 逻辑保持一致，用于比对人读结论。"""
    t = set()
    if grades["bgrad"] == "低":
        t.add("边界模糊")
    if grades["asym"] == "高":
        t.add("不对称")
    if grades["ellip"] == "高":
        t.add("拉长")
    if grades["c_hetero"] == "高":
        t.add("颜色混杂")
    return t


def run_val():
    probs = np.load(OUTPUT_DIR / "unet_probs_val_best.npy")
    if probs.dtype == np.uint8 or probs.max() > 1.5:
        probs = probs.astype(np.float32) / 255.0
    stems = [s.strip() for s in (OUTPUT_DIR / "val_stems.txt").read_text(encoding="utf-8").splitlines() if s.strip()]

    rows = []
    for i, stem in enumerate(stems):
        ip = PROCESSED_DIR / "val" / "images" / f"{stem}.jpg"
        mp = PROCESSED_DIR / "val" / "masks" / f"{stem}.png"
        if not ip.exists() or not mp.exists():
            continue
        img, gt = read_image(ip), read_mask(mp)
        pred = (probs[i] > MAIN_THR).astype(np.uint8)
        if pred.sum() < la.qg.MIN_AREA_PX or gt.sum() < la.qg.MIN_AREA_PX:
            continue

        rp, rg = la.analyze(img, pred), la.analyze(img, gt)
        fp, fg = la.qg.features(img, pred), la.qg.features(img, gt)
        rows.append({
            "stem": stem, "iou": iou(pred, gt), "contrast": rp["values"]["contrast"],
            "gate": "警告" if rp["values"]["contrast"] < la.qg.CONTRAST_WARN
                    else ("注意" if rp["values"]["contrast"] < la.qg.CONTRAST_OK else "可信"),
            **{f"p_{k}": rp["values"][k] for k in KEYS},
            **{f"g_{k}": rg["values"][k] for k in KEYS},
            **{f"pg_{k}": rp["grades"][k] for k in KEYS},
            **{f"gg_{k}": rg["grades"][k] for k in KEYS},
            # 已淘汰的旧指标，作对照
            "p_compact": fp["compact"], "g_compact": fg["compact"],
            "p_solidity": fp["solidity"], "g_solidity": fg["solidity"],
        })
        if len(rows) % 100 == 0:
            print(f"  ... {len(rows)} 张", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "lesion_abcd_consistency.csv", index=False, encoding="utf-8-sig")
    n = len(df)
    print(f"\n有效样本 = {n} 张（预测 vs GT 双口径）\n")

    # ---------------- Q1 ----------------
    print("=" * 88)
    print("Q1 预测掩膜 vs GT 掩膜：分析结论稳不稳")
    print("-" * 88)
    print(f"{'维度':<16}{'Spearman ρ':>11}{'MAE':>8}{'严格':>8}{'相邻±1':>8}{'二档':>8}{'GT侧(低/中/高)':>18}")
    print("-" * 88)
    q1 = {}
    for k in KEYS:
        p, g = df[f"p_{k}"], df[f"g_{k}"]
        ok = np.isfinite(p) & np.isfinite(g)
        rho = float(stats.spearmanr(p[ok], g[ok]).statistic)
        mae = float(np.mean(np.abs(p[ok] - g[ok])))
        strict = float((df[f"pg_{k}"] == df[f"gg_{k}"]).mean())
        adj = float((df[f"pg_{k}"].map(LV) - df[f"gg_{k}"].map(LV)).abs().le(1).mean())
        binary = float(((df[f"pg_{k}"] == "高") == (df[f"gg_{k}"] == "高")).mean())
        vc = df[f"gg_{k}"].value_counts()
        dist = f"{vc.get('低',0)}/{vc.get('中',0)}/{vc.get('高',0)}"
        print(f"{CN[k]:<16}{rho:>11.3f}{mae:>8.3f}{strict:>7.1%}{adj:>8.1%}{binary:>8.1%}{dist:>18}")
        q1[k] = {"rho": round(rho, 3), "mae": round(mae, 3), "strict": round(strict, 3),
                 "adjacent": round(adj, 3), "binary": round(binary, 3)}

    print("\n对照：已淘汰的旧 B 指标（同批样本）")
    for k, nm in (("compact", "圆度"), ("solidity", "实度")):
        p, g = df[f"p_{k}"], df[f"g_{k}"]
        ok = np.isfinite(p) & np.isfinite(g)
        rho = float(stats.spearmanr(p[ok], g[ok]).statistic)
        print(f"  {nm:<8} ρ = {rho:+.3f}   ← 测的是预测轮廓，非真实边界，已移除")

    # 结论句一致性
    tg_g = [tags({k: df.loc[i, f"gg_{k}"] for k in KEYS}) for i in df.index]
    tg_p = [tags({k: df.loc[i, f"pg_{k}"] for k in KEYS}) for i in df.index]
    exact = np.mean([a == b for a, b in zip(tg_g, tg_p)])
    recall = np.mean([(len(a & b) / len(a)) if a else 1.0 for a, b in zip(tg_g, tg_p)])
    jacc = np.mean([(len(a & b) / len(a | b)) if (a | b) else 1.0 for a, b in zip(tg_g, tg_p)])
    print(f"\n描述结论一致性（GT 口径为参照）：完全一致 {exact:.1%}，"
          f"问题项召回 {recall:.1%}，Jaccard {jacc:.1%}")

    # ---------------- Q2 ----------------
    print("\n" + "=" * 88)
    print("Q2 与门控是否重复：各形态档的实际 IoU（全体）")
    print("-" * 88)
    print(f"{'维度':<16}{'低档 IoU':>18}{'中档 IoU':>18}{'高档 IoU':>18}{'KW p':>10}")
    print("-" * 88)
    q2 = {}
    for k in KEYS:
        cells, mus = [], []
        for lv in la.LEVELS:
            s = df.loc[df[f"pg_{k}"] == lv, "iou"].dropna()
            cells.append(s)
            mus.append(f"{s.mean():.3f} (n={len(s)})" if len(s) else "—")
        groups = [c.values for c in cells if len(c) >= 5]
        p = stats.kruskal(*groups).pvalue if len(groups) >= 2 else np.nan
        print(f"{CN[k]:<16}{mus[0]:>18}{mus[1]:>18}{mus[2]:>18}{p:>10.3f}")
        q2[k] = {"iou_by_grade": [round(float(c.mean()), 3) if len(c) else None for c in cells],
                 "kruskal_p": round(float(p), 4) if np.isfinite(p) else None}

    print("\n同上，只看门控『可信』档（排除浅色病变混杂）：")
    sub = df[df["gate"] == "可信"]
    print(f"{'维度':<16}{'低档 IoU':>18}{'中档 IoU':>18}{'高档 IoU':>18}{'KW p':>10}   n={len(sub)}")
    print("-" * 88)
    q2b = {}
    for k in KEYS:
        cells, mus = [], []
        for lv in la.LEVELS:
            s = sub.loc[sub[f"pg_{k}"] == lv, "iou"].dropna()
            cells.append(s)
            mus.append(f"{s.mean():.3f} (n={len(s)})" if len(s) else "—")
        groups = [c.values for c in cells if len(c) >= 5]
        p = stats.kruskal(*groups).pvalue if len(groups) >= 2 else np.nan
        print(f"{CN[k]:<16}{mus[0]:>18}{mus[1]:>18}{mus[2]:>18}{p:>10.3f}")
        q2b[k] = {"iou_by_grade": [round(float(c.mean()), 3) if len(c) else None for c in cells],
                  "kruskal_p": round(float(p), 4) if np.isfinite(p) else None}

    print("\n各维度与逐图 IoU 的 Spearman ρ（门控 contrast ≈ 0.48，作对照）：")
    rho_iou = {}
    for k in list(KEYS) + ["contrast"]:
        col = "contrast" if k == "contrast" else f"p_{k}"
        p, y = df[col], df["iou"]
        ok = np.isfinite(p) & np.isfinite(y)
        r = float(stats.spearmanr(p[ok], y[ok]).statistic)
        rho_iou[k] = round(r, 3)
        name = "对比度（门控）" if k == "contrast" else CN[k]
        print(f"  {name:<16} ρ = {r:+.3f}")

    summary = {"n": n, "q1_consistency": q1,
               "description_agreement": {"exact": round(float(exact), 3),
                                          "recall": round(float(recall), 3),
                                          "jaccard": round(float(jacc), 3)},
               "q2_iou_by_grade_all": q2, "q2_iou_by_grade_gate_ok": q2b,
               "rho_with_iou": rho_iou}
    (OUTPUT_DIR / "lesion_abcd_test.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ outputs/lesion_abcd_consistency.csv / lesion_abcd_test.json")


if __name__ == "__main__":
    run_val()
