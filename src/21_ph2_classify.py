"""第 21 步：ABCD 良恶性分类的跨库外部测试（PH2，训练时完全没见过）。

口径：PH2 200 张 → 模型预测掩膜（集成+TTA，与 ISIC 完全同口径）→ 提同一套
11 维特征 → 套 ISIC train 训出的逻辑回归（abcd_classifier.json）→ 报外部成绩。

标签：PH2_dataset.txt，恶性 = 组织学含 melanoma / 临床编码 2（黑色素瘤 40 张）。
产物：outputs/ph2_classify.csv 逐张 + 终端汇总。
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import OUTPUT_DIR  # noqa: E402
from src.pipeline_utils import read_image, read_mask  # noqa: E402
from src import lesion_analysis as la  # noqa: E402
from src import quality_gate as qg  # noqa: E402

PH2_ROOT = PROJECT_ROOT / "PH2Dataset"
PH2_IMG_DIR = PH2_ROOT / "PH2 Dataset images"
LABEL_TXT = PH2_ROOT / "PH2_dataset.txt"
OUT_CSV = OUTPUT_DIR / "ph2_classify.csv"
OUT_JSON = OUTPUT_DIR / "ph2_classify_summary.json"


def _load_demo_module():
    path = PROJECT_ROOT / "src" / "05_demo_cli.py"
    spec = importlib.util.spec_from_file_location("demo05", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_labels() -> pd.DataFrame:
    """从 PH2_dataset.txt 解析诊断标签。"""
    rows = []
    txt = LABEL_TXT.read_text(encoding="utf-8")
    for line in txt.splitlines():
        parts = [p.strip() for p in line.split("||")]
        if len(parts) < 4 or not parts[1].startswith("IMD"):
            continue
        name, hist, clin = parts[1], parts[2], parts[3]
        h = hist.lower()
        mel = ("melanoma" in h or "lentigo maligna" in h or clin == "2")
        rows.append(dict(name=name, hist=hist, clin=clin, y=int(mel)))
    df = pd.DataFrame(rows).drop_duplicates("name")
    return df.set_index("name")


def sens_at_spec(y, p, target=0.90):
    """召回达到 target 时的特异度。"""
    y = np.asarray(y); p = np.asarray(p)
    n_pos = int(y.sum()); n_neg = int((y == 0).sum())
    order = np.argsort(-p)
    tp = 0
    for i in order:
        if y[i] == 1:
            tp += 1
            if tp / n_pos >= target:
                thr = p[i]
                break
    else:
        return float("nan")
    pred = p >= thr
    spec = float(((pred == 0) & (y == 0)).sum() / n_neg)
    return spec


def main():
    lab = load_labels()
    print(f"标签：{len(lab)} 张，恶性 {int(lab.y.sum())} 张")

    demo = _load_demo_module()
    demo.load_model(use_bnd=True)

    mdl = json.loads((OUTPUT_DIR / "abcd_classifier.json").read_text(encoding="utf-8"))
    feats = mdl["features"]
    thr = mdl["threshold"]

    rows = []
    dirs = sorted(p for p in PH2_IMG_DIR.iterdir() if p.is_dir())
    for k, d in enumerate(dirs, 1):
        n = d.name
        img_p = d / f"{n}_Dermoscopic_Image" / f"{n}.bmp"
        gt_p = d / f"{n}_lesion" / f"{n}_lesion.bmp"
        if not img_p.exists() or n not in lab.index:
            continue
        img = read_image(img_p)
        pred, _ = demo.predict(img, use_tta=True)
        if pred.sum() < qg.MIN_AREA_PX:
            rows.append(dict(name=n, y=int(lab.at[n, "y"]), prob=np.nan,
                             iou=np.nan, contrast=np.nan))
            continue
        if img.shape[:2] != pred.shape:
            import cv2
            img = cv2.resize(img, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_AREA)
        res = la.analyze(img, pred)
        ext = la.extended_features(img, pred)
        x = []
        for f in feats:
            x.append(float(res["values"].get(f, ext.get(f, np.nan))))
        z = (np.asarray(x) - np.asarray(mdl["mean"])) / np.asarray(mdl["scale"])
        prob = float(1.0 / (1.0 + np.exp(-(z @ np.asarray(mdl["coef"]) + mdl["intercept"]))))
        gt = read_mask(gt_p)
        if gt.shape != pred.shape:
            import cv2
            gt = cv2.resize(gt, (pred.shape[1], pred.shape[0]), interpolation=cv2.INTER_NEAREST)
        inter = int(np.logical_and(pred > 0, gt > 0).sum())
        union = int(np.logical_or(pred > 0, gt > 0).sum())
        rows.append(dict(name=n, y=int(lab.at[n, "y"]), prob=prob,
                         iou=inter / union if union else np.nan,
                         contrast=res["values"]["contrast"],
                         **{f: x[i] for i, f in enumerate(feats)}))
        if k % 50 == 0:
            print(f"  {k}/{len(dirs)}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    d = df.dropna(subset=["prob"])
    y, p = d.y.values, d.prob.values
    from sklearn.metrics import roc_auc_score
    pred_bin = (p >= thr).astype(int)
    n_pos = int((y == 1).sum()); n_neg = int((y == 0).sum())
    tp = int(((pred_bin == 1) & (y == 1)).sum())
    fp = int(((pred_bin == 1) & (y == 0)).sum())
    fn = int(((pred_bin == 0) & (y == 1)).sum())
    tn = int(((pred_bin == 0) & (y == 0)).sum())
    acc = (tp + tn) / len(d)
    sens = tp / n_pos if n_pos else float("nan")
    spec = tn / n_neg if n_neg else float("nan")
    auc = roc_auc_score(y, p)
    s90 = sens_at_spec(y, p, 0.90)
    iou_mean = float(df.iou.mean())

    summary = dict(
        n=len(d), n_mel=n_pos, n_benign=n_neg,
        acc=round(acc, 4), sensitivity=round(sens, 4), specificity=round(spec, 4),
        auc=round(float(auc), 4), sens90_spec=round(float(s90), 4),
        threshold=thr, mean_iou=round(iou_mean, 4),
    )
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== PH2 外部测试（ISIC 训练模型，零微调直接套用）===")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
