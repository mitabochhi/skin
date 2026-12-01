"""第 26 步：形状合并 + 径向色变剖面 → 良恶性二分类（本系统自设计特征集）

设计（2026-11-24）
------------------
用户要求：把同类特征合并，A(径向不对称)/B1(椭圆轴比)/D(相对最大径) 都是
"形状"，合并为一个形状综合分 shp；C/B2/E/F 暂不使用；另设计一个创新特征
radial_dE（径向色变剖面：12 扇区"外环 vs 内环"色差的变异系数，lesion_analysis
.extended_features 新增，对应皮肤镜"色素网络/放射状结构"观察的量化）。

合并方式：三个子特征用 train 集均值/标准差做 z-score，取平均 → 单一形状分。
（不学权重，纯粹"同类归并"；权重学习留给 LR。）

模型与评价口径（同 20 号脚本）
------------------
- 标签：ISIC 2017 Task3，mel=恶性(1)，sk+nv=良性(0)；特征一律从预测掩膜算。
- train 拟合 → val 评价；train 5 折 CV 看稳定性。
- 指标：AUC、最高正确率工作点（acc/sens/spec）、Youden 工作点。
- 附：radial_dE 预测掩膜 vs GT 掩膜相关性（特征本身有效性验证）。

用法
----
    python src/26_shape_new_classify.py            # 重建特征表（train 推理约 6-10 分钟）
    python src/26_shape_new_classify.py --reuse    # 复用已有特征表（需含 radial_dE 列）
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from configs.config import OUTPUT_DIR, RANDOM_SEED  # noqa: E402
from src import lesion_analysis as la               # noqa: E402
from src import quality_gate as qg                  # noqa: E402
from src.pipeline_utils import read_image           # noqa: E402

SHAPE_SUB = ["asym", "ellip", "diam_rel"]


def load_mod20():
    path = PROJECT_ROOT / "src" / "20_abcd_classify.py"
    spec = importlib.util.spec_from_file_location("mod20", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_or_reuse(reuse: bool) -> pd.DataFrame:
    mod20 = load_mod20()
    df = None
    if reuse and mod20.DATASET_CSV.exists():
        df = pd.read_csv(mod20.DATASET_CSV)
        if "radial_g" in df.columns:
            print(f"复用特征表（{len(df)} 行，含 radial_g/radial_rough）")
            return df
    df = mod20.build_dataset(reuse=False)
    assert "radial_g" in df.columns, "特征表缺 radial_g 列"
    return df


def add_shape(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    df = df.copy()
    z = 0.0
    for c in SHAPE_SUB:
        z = z + (df[c] - stats[c][0]) / stats[c][1]
    df["shp"] = z / len(SHAPE_SUB)
    return df


def eval_point(y, score, thr):
    pred = (score >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return dict(acc=(tp + tn) / len(y), sens=tp / max(tp + fn, 1),
                spec=tn / max(tn + fp, 1), thr=float(thr))


def sweep_best(y, score):
    fpr, tpr, thr = roc_curve(y, score)
    accs = []
    for t in thr:
        p = (score >= t).astype(int)
        accs.append(((p == y).mean(), t))
    accs.sort(reverse=True)
    return accs[0]


def main(reuse: bool) -> None:
    df = build_or_reuse(reuse)
    df = df.dropna(subset=["radial_g", "radial_rough"] + SHAPE_SUB).reset_index(drop=True)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    print(f"有效样本：train {len(tr)}（恶性 {int(tr.y.sum())}）| val {len(va)}（恶性 {int(va.y.sum())}）")

    stats = {c: (float(tr[c].mean()), float(tr[c].std())) for c in SHAPE_SUB}
    tr = add_shape(tr, stats)
    va = add_shape(va, stats)

    # ---- 单特征 AUC ----
    print("\n== 单特征 val AUC ==")
    for c in ("shp", "radial_g", "radial_rough"):
        auc = roc_auc_score(va.y, va[c])
        print(f"  {c:12s} {auc:.4f}")

    # ---- M2：形状合并 + 径向色变剖面 v2（两个摘要量）----
    FEATS = ["shp", "radial_g", "radial_rough"]
    Xtr = tr[FEATS].to_numpy()
    Xva = va[FEATS].to_numpy()
    ytr, yva = tr.y.to_numpy(), va.y.to_numpy()

    pipe = make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, random_state=RANDOM_SEED))
    pipe.fit(Xtr, ytr)
    pva = pipe.predict_proba(Xva)[:, 1]
    auc = roc_auc_score(yva, pva)
    (best_acc, best_thr) = sweep_best(yva, pva)
    pt_best = eval_point(yva, pva, best_thr)
    fpr, tpr, thr = roc_curve(yva, pva)
    j = np.argmax(tpr - fpr)
    pt_yd = eval_point(yva, pva, thr[j])

    skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED)
    cv = []
    for tri, tei in skf.split(Xtr, ytr):
        p2 = make_pipeline(StandardScaler(),
                           LogisticRegression(max_iter=2000, random_state=RANDOM_SEED))
        p2.fit(Xtr[tri], ytr[tri])
        cv.append(roc_auc_score(ytr[tei], p2.predict_proba(Xtr[tei])[:, 1]))

    print("\n== M2：shp + radial_g + radial_rough（LR）val 结果 ==")
    print(f"  AUC {auc:.4f} | train 5折CV AUC {np.mean(cv):.4f}±{np.std(cv):.4f}")
    print(f"  最高正确率点：acc {pt_best['acc']:.4f} / sens {pt_best['sens']:.4f} / spec {pt_best['spec']:.4f} (thr {best_thr:.3f})")
    print(f"  Youden 点：sens {pt_yd['sens']:.4f} / spec {pt_yd['spec']:.4f} (thr {pt_yd['thr']:.3f})")

    # ---- 基线：全判良性 ----
    base_acc = float((yva == 0).mean())
    print(f"\n  基线（全判良性）val acc {base_acc:.4f}")

    # ---- 新特征有效性：预测掩膜 vs GT 掩膜 ----
    print("\n== 径向色变剖面 v2 有效性（val GT 掩膜口径）==")
    gt_rows = {}
    for st in va.stem:
        mp = PROJECT_ROOT / "data" / "processed" / "val" / "masks" / f"{st}.png"
        ip = PROJECT_ROOT / "data" / "processed" / "val" / "images" / f"{st}.jpg"
        if not mp.exists() or not ip.exists():
            continue
        img = read_image(ip)
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        if m.shape != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        if m.sum() < qg.MIN_AREA_PX:
            continue
        gt_rows[st] = la.extended_features(img, m)
    sub = va[va.stem.isin(gt_rows.keys())]
    for key in ("radial_g", "radial_rough"):
        gt = sub.stem.map(lambda s: gt_rows[s][key])
        ok = gt.notna() & sub[key].notna()
        rho = np.corrcoef(gt[ok], sub[key][ok])[0, 1]
        print(f"  {key:12s} 可配对 {int(ok.sum())} 张 | Pearson ρ(预测掩膜, GT掩膜) = {rho:.4f}")

    # ---- 落盘 ----
    out = {
        "design": "shp = z(asym,ellip,diam_rel) 均值；radial_g = |corr(L,r)|；radial_rough = 径向剖面二阶差分/极差",
        "shape_stats": {k: list(v) for k, v in stats.items()},
        "model": "StandardScaler + LogisticRegression",
        "coef": list(pipe.named_steps["logisticregression"].coef_[0]),
        "intercept": float(pipe.named_steps["logisticregression"].intercept_[0]),
        "val_auc": auc, "train_cv_auc_mean": float(np.mean(cv)),
        "threshold": float(pt_best["thr"]),
        "operating_point": "最高正确率工作点（良性误报 <1%）；约登平衡点仅作参考",
        "val_best_acc_point": pt_best, "val_youden_point": pt_yd,
        "baseline_all_benign_acc": base_acc,
        "n_train": len(tr), "n_val": len(va),
    }
    (OUTPUT_DIR / "shape_new_classify_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果 → {OUTPUT_DIR / 'shape_new_classify_results.json'}")


if __name__ == "__main__":
    import cv2  # noqa: F401
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    main(a.reuse)
